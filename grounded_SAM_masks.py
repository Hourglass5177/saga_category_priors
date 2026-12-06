import os
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np
from segment_anything import (SamAutomaticMaskGenerator, SamPredictor,
                              sam_model_registry)
from groundingdino.util.inference import Model
import supervision as sv
import pickle
import hashlib
from utils.resource_exit import resource_error_handler

def words_to_tensors(word_list, dim=32, device='cpu'):
    """
    Generate semantic features with equiangular distribution on unit hypersphere.
    Uses regular simplex projection to maximize minimum inter-point distance.

    This method produces features where all pairwise distances are equal and
    maximally separated, which is optimal for semantic class discrimination.

    For n classes in dim dimensions, requires n <= dim + 1.

    Args:
        word_list: List of class names
        dim: Feature dimension (default: 32)
        device: torch device

    Returns:
        Tensor of shape (len(word_list), dim) with normalized features
    """
    num_classes = len(word_list)
    
    # --- 策略 1: 解析解 (SVD分解) ---
    # 适用于维度足够容纳单纯形的情况 (dim >= N - 1)
    # 这种方法生成的任意两点间余弦相似度恒定为 -1/(N-1)
    if dim >= num_classes - 1:
        # 1. 构建中心化矩阵 M = I - 1/N * J
        # M 的每一行代表一个顶点，但它们位于 N 维空间
        # 通过 SVD 降维到 N-1 维
        M = torch.eye(num_classes, device=device) - (1.0 / num_classes)
        
        # 2. SVD 分解
        # M 是半正定矩阵，秩为 N-1
        U, S, _ = torch.linalg.svd(M)
        
        # 3. 提取前 N-1 个特征向量并缩放
        # 我们取 U 的部分列作为特征，此时行向量模长为 sqrt((N-1)/N)
        # 为了归一化，我们需要除以这个模长，或者直接最后做一次 F.normalize
        # 理论上只取前 num_classes - 1 列即可构建单纯形
        feats = U[:, :num_classes - 1]
        
        # 4. 填充零以匹配目标维度 dim
        # 当前 feats 形状为 (N, N-1)，需要 pad 到 (N, dim)
        pad_size = dim - (num_classes - 1)
        if pad_size > 0:
            feats = F.pad(feats, (0, pad_size), "constant", 0)
            
    # --- 策略 2: 优化解 (梯度下降) ---
    # 适用于维度不足的情况 (dim < N - 1)，即强行把 N 个点塞进低维空间
    else:
        # 使用确定性种子确保可重现性
        words = sorted(word_list)
        seed = int(hashlib.md5("|".join(words).encode()).hexdigest()[:8], 16)
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        # 初始化随机向量（使用确定性生成器）
        feats = torch.randn(num_classes, dim, device=device, generator=g)
        feats.requires_grad = True

        # 使用优化器调整位置
        optimizer = torch.optim.Adam([feats], lr=0.1)
        
        # 迭代寻找最小化余弦相似度（即最大化角度）的布局
        # 这种布局称为 ETF (Equiangular Tight Frame)
        for _ in range(200):
            optimizer.zero_grad()
            
            # 归一化
            feats_norm = F.normalize(feats, p=2, dim=1)
            
            # 计算 Gram 矩阵 (余弦相似度矩阵)
            gram = torch.mm(feats_norm, feats_norm.t())
            
            # 目标：让非对角线元素的平方和最小（即让所有向量尽可能正交或反向）
            # 或者逼近 Welch Bound (理论下界)
            # 简单的损失函数：最小化 Gram 矩阵与单位阵的差异 (除了对角线)
            target = torch.eye(num_classes, device=device)
            
            # 仅优化非对角部分，使其尽可能小（趋向于 -1/(N-1) 或 Welch Bound）
            # 这里使用 Frobenius 范数作为 loss 推动特征分离
            loss = (gram - target).pow(2).mean()
            
            loss.backward()
            optimizer.step()
        
        # 最后关闭梯度
        feats = feats.detach()

    # 最后确保严格归一化
    feats = F.normalize(feats, p=2, dim=1)
    
    return feats

def class_token_spans(caption, classes):
    """Character span of each class name inside ``". ".join(classes) + "."``."""
    spans, cursor = [], 0
    for name in classes:
        start = caption.index(name, cursor)
        spans.append([[start, start + len(name)]])
        cursor = start + len(name)
    return spans


def span_predict_with_classes(model, image, classes, box_threshold):
    """``--label_mode span``: class = argmax of the mean token probability over each
    class's own token span (GroundingDINO's COCO-eval method).

    Boxes are kept exactly as ``predict_with_classes`` keeps them (max token probability
    above ``box_threshold``) and carry the same confidence, so only the box -> class
    mapping changes. The phrase path drops "trash can" whenever only "trash" clears
    ``text_threshold`` (2026-12-06 audit: 0 of 16520 stored labels).
    """
    from groundingdino.util.vl_utils import create_positive_map_from_span

    caption = ". ".join(classes) + "."
    tensor = Model.preprocess_image(image).to(model.device)
    with torch.no_grad():
        outputs = model.model(tensor[None], captions=[caption])
    prob = outputs["pred_logits"].sigmoid()[0]
    keep = prob.max(dim=1)[0] > box_threshold
    positive = create_positive_map_from_span(
        model.model.tokenizer(caption), class_token_spans(caption, classes)).to(prob.device)
    class_ids = (prob[keep] @ positive.T).argmax(dim=1).cpu().numpy()
    height, width = image.shape[:2]
    detections = Model.post_process_result(
        source_h=height, source_w=width,
        boxes=outputs["pred_boxes"][0][keep].cpu(),
        logits=prob[keep].max(dim=1)[0].cpu())
    detections.class_id = np.array([int(value) for value in class_ids], dtype=object)
    return detections


def mask_to_storage(masks, rotated):
    """Masks are stored in the original image orientation. With ``--rotate cw`` the
    detection ran on a clockwise-rotated image, so rotate the masks back (counter-
    clockwise = transpose + vertical flip); with ``--rotate none`` store them as-is."""
    return masks.permute(0, 2, 1).flip(1) if rotated else masks


@resource_error_handler("语义识别Mask提取阶段")
def main():

        parser = ArgumentParser(description="SAM masks extracting params")
    
        parser.add_argument("--images_path", '-s', type=str, required=True)
        parser.add_argument("--masks_path", type=str, required=True)
        parser.add_argument("--labels_path", type=str, required=True)
        parser.add_argument("--label_features_path", type=str, required=True)
        parser.add_argument("--progress_path", type=str, required=True)
        parser.add_argument("--annotated_images_path", '-a', type=str, default=None)
        parser.add_argument('--images', type=str, default='images')
        parser.add_argument("--sam_checkpoint_path", default='weights/sam_vit_h_4b8939.pth', type=str)
        parser.add_argument("--sam_arch", default="vit_h", type=str)
        parser.add_argument("--groundingdino_checkpoint_path", default='weights/groundingdino_swint_ogc.pth', type=str)
        parser.add_argument("--groundingdino_config_path", default='weights/GroundingDINO_SwinT_OGC.py', type=str)
        parser.add_argument("--downsample", default=1, type=int)
        parser.add_argument("--downsample_type", default='image', type=str, choices=['image', 'mask'], help="Downsample then segment, or segment then downsample.")
        parser.add_argument('--classes', nargs='+', type=str, default=[
            'chair', 'table', 'plant', 'flower', 'foliage', 'tv', 'painting', 'sofa',
            'cabinet', 'bed', 'wall', 'floor', 'ceiling', 'person', 'socket', 'remote',
            'key', 'book', 'lighting', 'switch', 'door', 'window', 'lamp', 'speaker',
            'computer', 'fan', 'refrigerator', 'robot', 'cup', 'vase', 'phone', 'trash can'
        ])
        parser.add_argument('--box_threshold', type=float, default=0.35)
        parser.add_argument('--text_threshold', type=float, default=0.35)
        parser.add_argument('--nms_threshold', type=float, default=0.8)
        # 2026-12-06: defaults keep the teacher's behaviour. ScanNet / ScanNet++ frames are
        # upright, where --rotate none keeps ~63% more boxes; --label_mode span recovers
        # multi-word classes such as "trash can" (see tools/dino_label_audit.py).
        parser.add_argument('--rotate', choices=['cw', 'none'], default='cw')
        parser.add_argument('--label_mode', choices=['phrase', 'span'], default='phrase')

        args = parser.parse_args()
    
        print("Initializing Grounded SAM...")
        model_type = args.sam_arch
        sam = sam_model_registry[model_type](checkpoint=args.sam_checkpoint_path).to('cuda')
        sam_predictor = SamPredictor(sam)
        grounding_dino_model = Model(model_config_path=args.groundingdino_config_path, model_checkpoint_path=args.groundingdino_checkpoint_path)

        downsample_manually = False
        if args.downsample == 1 or args.downsample_type == 'mask':
            images_path = args.images_path
        else:
            images_path = args.images_path
            downsample_manually = True
            print("No downsampled images, do it manually.")

        assert os.path.exists(images_path) and "Please specify a valid image root"
        masks_path = args.masks_path
        os.makedirs(masks_path, exist_ok=True)
        labels_path = args.labels_path
        os.makedirs(labels_path, exist_ok=True)
        if args.annotated_images_path:
            os.makedirs(args.annotated_images_path, exist_ok=True)
        # detections_path = os.path.join(args.output_path, 'detections')
        # os.makedirs(detections_path, exist_ok=True)
        # rgb_masks_path = os.path.join(args.output_path, 'rgb_masks')
        # os.makedirs(rgb_masks_path, exist_ok=True)
    
        print("Extracting Grounded SAM masks...")
        # Prompting SAM with detected boxes
        def segment(sam_predictor: SamPredictor, image: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
            sam_predictor.set_image(image)
            result_masks = []
            for box in xyxy:
                masks, scores, logits = sam_predictor.predict(
                    box=box,
                    multimask_output=True
                )
                index = np.argmax(scores)
                result_masks.append(masks[index])
            return np.array(result_masks)
        def rotate_detections_90_ccw(detections, image_width, image_height):
            # 提取原始检测框坐标
            x1, y1, x2, y2 = detections.xyxy.T

            # 计算旋转后的坐标
            new_x1 = y1
            new_y1 = image_width - x2
            new_x2 = y2
            new_y2 = image_width - x1

            # 更新检测框坐标
            rotated_boxes = np.stack([new_x1, new_y1, new_x2, new_y2], axis=1)
            detections.xyxy = rotated_boxes

            return detections
        label_features_parent = os.path.dirname(os.path.abspath(args.label_features_path))
        os.makedirs(label_features_parent, exist_ok=True)
        torch.save(words_to_tensors(args.classes), args.label_features_path)
        length = len(sorted([e for e in os.listdir(images_path) if e.endswith('.jpg')]))
        for i, image_name in tqdm(list(enumerate(sorted([e for e in os.listdir(images_path) if e.endswith('.jpg')])))):
            with open(args.progress_path, 'w') as f:
                f.write(str((i+1)*100//length))
            image = cv2.imread(os.path.join(images_path, image_name))
            rotated = args.rotate == 'cw'
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if rotated else image
            if downsample_manually:
                rotated_image = cv2.resize(rotated_image,dsize=(rotated_image.shape[1] // args.downsample, rotated_image.shape[0] // args.downsample),fx=1,fy=1,interpolation=cv2.INTER_LINEAR)
            if args.label_mode == 'span':
                detections = span_predict_with_classes(
                    grounding_dino_model, rotated_image, args.classes, args.box_threshold)
            else:
                detections = grounding_dino_model.predict_with_classes(
                    image=rotated_image,
                    classes=args.classes,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold
                )
            # detections.metadata.update({
            #     'label_to_class': dict(enumerate(args.classes)),
            #     'downsample': args.downsample,
            #     'image_height': image.shape[0],
            #     'image_width': image.shape[1]})
            # NMS post process
            nms_idx = torchvision.ops.nms(
                torch.from_numpy(detections.xyxy), 
                torch.from_numpy(detections.confidence), 
                args.nms_threshold
            ).numpy().tolist()
            detections.xyxy = detections.xyxy[nms_idx]
            detections.confidence = detections.confidence[nms_idx]
            detections.class_id = detections.class_id[nms_idx]

            # 过滤掉class_id为None的检测结果
            valid_idx = [i for i, c in enumerate(detections.class_id) if c is not None]
            detections.xyxy = detections.xyxy[valid_idx]
            detections.confidence = detections.confidence[valid_idx]
            detections.class_id = detections.class_id[valid_idx]
            
            # 将class_id转换为np.int64类型
            if len(detections.class_id) > 0:
                detections.class_id = np.array(detections.class_id, dtype=np.int64)

            # convert detections to masks
            detections.mask = segment(
                sam_predictor=sam_predictor,
                image=cv2.cvtColor(rotated_image, cv2.COLOR_BGR2RGB),
                xyxy=detections.xyxy
            )
            # with open(os.path.join(detections_path, f'{os.path.splitext(os.path.basename(image_name))[0]}.pkl'), "wb") as file:
            #     pickle.dump(detections, file)

            mask_list=[]
            # background = torch.ones(image.shape[:2], dtype=torch.bool)
            # if args.downsample_type == 'mask':
            #     background = torch.ones((image.shape[0] // args.downsample, image.shape[1] // args.downsample), dtype=torch.bool)
            for mask in detections.mask:
                mask_score = torch.from_numpy(mask).float()

                if args.downsample_type == 'mask':
                    mask_score = torch.nn.functional.interpolate(mask_score[None, None, ...], size=(rotated_image.shape[0] // args.downsample, rotated_image.shape[1] // args.downsample) , mode='bilinear', align_corners=False).squeeze()
                    mask_score[mask_score >= 0.5] = 1
                    mask_score[mask_score != 1] = 0
                mask_score = mask_score.bool()
                # background = background & ~mask_score
                mask_list.append(mask_score)
            # mask_list.append(background)
            if len(mask_list)!=0:
                masks = torch.stack(mask_list, dim=0)
                torch.save(mask_to_storage(masks, rotated), os.path.join(masks_path, f'{os.path.splitext(os.path.basename(image_name))[0]}.pt')) # bool[masks, h, w]
                torch.save(torch.from_numpy(detections.class_id), os.path.join(labels_path, f'{os.path.splitext(os.path.basename(image_name))[0]}.pt')) # int[masks]

            if args.annotated_images_path:
                box_annotator = sv.BoxAnnotator()
                mask_annotator = sv.MaskAnnotator()
                label_annotator = sv.LabelAnnotator()
                labels = [
                    f"{args.classes[class_id]} {confidence:0.2f}" 
                    for _, _, confidence, class_id, _, _ 
                    in detections]
                annotated_image = mask_annotator.annotate(scene=rotated_image.copy(), detections=detections)
                annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
                annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)
                cv2.imwrite(os.path.join(args.annotated_images_path, f'{os.path.splitext(os.path.basename(image_name))[0]}.jpg'), cv2.rotate(annotated_image, cv2.ROTATE_90_COUNTERCLOCKWISE) if rotated else annotated_image)

if __name__ == '__main__':
    main()
