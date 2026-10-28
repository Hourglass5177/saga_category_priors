"""Fixed public category definitions, written before this run's predictions.

Part vocabulary is informed by PACO's public taxonomy and ordinary object
definitions. These are optional structures, never a checklist of required parts.
No evaluation object, pixel annotation, or result is used to construct a card.
"""
from __future__ import annotations

VOCABULARY_SOURCES = [
    'https://arxiv.org/abs/2301.01795',
    'https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md',
]

# Three possible visible parts and two possible external neighbours per class.
WORDS = {
    'chair': (['chair back', 'chair seat', 'chair leg'], ['table', 'floor']),
    'table': (['tabletop', 'table leg', 'table frame'], ['chair', 'object on table']),
    'plant': (['plant leaf', 'plant stem', 'plant branch'], ['plant pot', 'table']),
    'flower': (['flower petal', 'flower stem', 'flower leaf'], ['vase', 'table']),
    'foliage': (['leaf', 'branch', 'stem'], ['plant pot', 'wall']),
    'tv': (['television screen', 'television frame', 'television stand'], ['cabinet', 'wall']),
    'painting': (['picture surface', 'picture frame', 'picture backing'], ['wall', 'shelf']),
    'sofa': (['sofa seat', 'sofa back', 'sofa arm'], ['table', 'floor']),
    'cabinet': (['cabinet door', 'cabinet body', 'cabinet handle'], ['wall', 'object on cabinet']),
    'bed': (['bed frame', 'mattress', 'headboard'], ['nightstand', 'floor']),
    'wall': (['wall surface', 'wall panel', 'wall corner'], ['painting', 'door']),
    'floor': (['floor surface', 'floor tile', 'floor board'], ['furniture leg', 'rug']),
    'ceiling': (['ceiling surface', 'ceiling panel', 'ceiling beam'], ['ceiling lamp', 'wall']),
    'person': (['person torso', 'person arm', 'person leg'], ['chair', 'held object']),
    'socket': (['electrical socket face', 'electrical socket frame', 'electrical outlet opening'], ['wall', 'plug']),
    'remote': (['remote control body', 'remote control buttons', 'remote control end'], ['table', 'sofa']),
    'key': (['key head', 'key shaft', 'key teeth'], ['table', 'lock']),
    'book': (['book cover', 'book spine', 'book pages'], ['shelf', 'another book']),
    'lighting': (['lamp shade', 'lamp body', 'lamp base'], ['ceiling', 'table']),
    'switch': (['light switch button', 'light switch faceplate', 'light switch frame'], ['wall', 'electrical cable']),
    'door': (['door panel', 'door handle', 'door hinge'], ['wall', 'floor']),
    'window': (['window glass', 'window frame', 'window sash'], ['wall', 'curtain']),
    'lamp': (['lamp shade', 'lamp stem', 'lamp base'], ['table', 'wall']),
    'speaker': (['speaker cabinet', 'speaker grille', 'speaker driver'], ['table', 'wall']),
    'computer': (['computer case', 'computer display', 'computer base'], ['desk', 'keyboard']),
    'fan': (['fan grille', 'fan support column', 'fan base'], ['table', 'wall']),
    'refrigerator': (['refrigerator body', 'refrigerator door', 'refrigerator handle'], ['cabinet', 'wall']),
    'robot': (['robot body', 'robot arm', 'robot base'], ['table', 'floor']),
    'cup': (['cup body', 'cup rim', 'cup handle'], ['table', 'saucer']),
    'vase': (['vase body', 'vase neck', 'vase rim'], ['table', 'flower']),
    'phone': (['telephone body', 'telephone keypad', 'telephone handset'], ['table', 'telephone cable']),
    'trash can': (['trash can body', 'trash can rim', 'trash can lid'], ['floor', 'nearby object']),
}

CAUTIONS = {
    'plant': 'A separate container is not automatically plant tissue; mark ambiguous plant/container annotation scope unknown.',
    'bed': 'Separate loose pillows, blankets, and bedside furniture are not automatically bed parts.',
    'computer': 'A laptop screen and keyboard may belong to its body; a separate desktop monitor and keyboard are separate objects. Distinguish visible subtype.',
    'fan': 'Pedestal, table, ceiling, and wall fans have different optional parts. A fan base may be intrinsic; the table supporting a fan is external.',
    'phone': 'Desk and mobile phones have different optional parts. A handset can belong to a desk telephone; detached accessories and cables are not forced into the instance.',
    'painting': 'A frame attached to the picture can belong to it. The supporting wall or shelf is external; a standalone empty frame is not automatically the same picture.',
    'door': 'Do not absorb adjacent wall or a separate architectural frame simply because it borders the door.',
    'book': 'Touching books remain separate instances.',
    'cup': 'A handle is optional; another cup or saucer remains separate.',
}


def cards(classes):
    result = {}
    for name in classes:
        parts, external = WORDS.get(name, ([], []))
        result[name] = dict(category=name, parts=parts, external=external,
            relations=[dict(subject=p, relation='may_be_part_of_target') for p in parts]
                      + [dict(subject=p, relation='external_to_target') for p in external],
            caution=CAUTIONS.get(name, 'Use visible attachment and instance identity; touching or matching class names alone do not establish ownership.'),
            optional_parts=True, unseen_parts='unknown', vocabulary_sources=VOCABULARY_SOURCES)
    return result


def shuffled(card):
    """Keep every word/region fixed; deterministically permute only relation slots."""
    copied = dict(card)
    rows = [dict(r) for r in card['relations']]
    labels = [r['relation'] for r in rows]
    labels = labels[2:] + labels[:2]
    for row, label in zip(rows, labels):
        row['relation'] = label
    copied['relations'] = rows
    # Caution is identical in D/E; do not secretly change any other information.
    return copied
