import json, sys
small = ("book", "socket", "switch", "cup", "lamp", "phone", "speaker", "trash can")
for f in sys.argv[1:]:
    d = json.load(open(f))
    r = lambda x: "%.2f/%.2f/%.2f" % (100 * x["value"], 100 * x["ap50"], 100 * x["ap25"])
    pc = d["small"]["per_class"]
    per = " ".join("%s %.1f/%.1f/%.1f" % (c[:4], 100 * pc[c]["historical_ap_50_95"], 100 * pc[c]["ap_0.50"], 100 * pc[c]["ap_0.25"]) for c in small if c in pc)
    print("%-28s all %s | small %s | large %s" % (f.split("/")[-1][:-5], r(d["overall"]), r(d["small"]), r(d["not_small"])))
    print("    ", per)
