# -*- coding: utf-8 -*-
"""构建中文维基地理编码评测集（方案 B，全自动，两遍扫描）：
Pass A：title→page_id 映射（仅坐标页）+ 重定向表；
Pass B：抽取含「带坐标内部链接地名」的句子 → span 级金标准 JSONL。
全自动核验：span 一致性 / 中国边界盒 / 候选去重 / 歧义统计（无需人工标注）。
"""
import bz2
import gzip
import hashlib
import json
import os
import re
import sys

RES = r"G:\研究\网络文本地名实体识别\实验3\external_baselines\_resources\zhwiki"
OUT = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode"
os.makedirs(OUT, exist_ok=True)

LAT_MIN, LAT_MAX = 3.86, 53.55
LON_MIN, LON_MAX = 73.66, 135.05

LINK_RE = re.compile(r"\[\[([^\[\]\|]+)(?:\|([^\[\]]*))?\]\]")
SENT_SPLIT = re.compile(r"[。！？；\n]")
REDIRECT_RE = re.compile(r"^\s*#(?:REDIRECT|重定向)\s*:?\s*\[\[([^\[\]]+)\]\]", re.I)
NS = "{http://www.mediawiki.org/xml/export-0.11/}"


def parse_geo_tags(path):
    """geo_tags.sql.gz → {page_id: (lat, lon)}。"""
    coords = {}
    row_re = re.compile(
        r"\((\d+),(\d+),'[^']*',(?:NULL|\d),"
        r"(NULL|[0-9.\-]+),(NULL|[0-9.\-]+)"
    )
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        data = fh.read()
    for m in row_re.finditer(data):
        _, pid, lat, lon = m.groups()
        if lat != "NULL" and lon != "NULL":
            coords[int(pid)] = (float(lat), float(lon))
    return coords


def strip_templates(text):
    """粗去模板 {{...}}（一层嵌套），避免 infobox 链接混入正文。"""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text[i: i + 2] == "{{":
            depth += 1
            i += 2
        elif text[i: i + 2] == "}}" and depth:
            depth -= 1
            i += 2
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def resolve(target, title2id, redirects, coords):
    if target in title2id:
        return coords[title2id[target]]
    t = redirects.get(target)
    if t and t in title2id:
        return coords[title2id[t]]
    return None


def iter_pages(dump):
    from lxml import etree
    context = etree.iterparse(bz2.open(dump, "rb"), events=("end",),
                              tag=NS + "page", recover=True)
    for _, elem in context:
        ns = elem.findtext(NS + "ns") or "0"
        if ns != "0":
            elem.clear()
            continue
        pid = elem.findtext(NS + "id") or "0"
        title = elem.findtext(NS + "title") or ""
        text = elem.findtext(NS + "revision/" + NS + "text") or ""
        elem.clear()
        yield pid, title, text


def main():
    dump = os.path.join(RES, "zhwiki-latest-pages-articles.xml.bz2")
    geotags = os.path.join(RES, "zhwiki-latest-geo_tags.sql.gz")
    if not os.path.exists(dump):
        print("MISSING dump:", dump, file=sys.stderr)
        sys.exit(2)
    coords = parse_geo_tags(geotags) if os.path.exists(geotags) else {}
    print(f"geo_tags 坐标条目: {len(coords)}", flush=True)

    out_jsonl = os.path.join(OUT, "zhwiki_geocode.jsonl")
    if os.path.exists(out_jsonl):
        os.remove(out_jsonl)

    # ---- Pass A：title→id（坐标页） + 重定向 ----
    title2id, redirects = {}, {}
    n = 0
    for pid, title, text in iter_pages(dump):
        n += 1
        if n % 200_000 == 0:
            print(f"[A] {n} 页，geo_title {len(title2id)}，重定向 {len(redirects)}", flush=True)
        if REDIRECT_RE.match(text):
            redirects[title] = REDIRECT_RE.match(text).group(1)
            continue
        pid_i = int(pid)
        if pid_i in coords:
            title2id[title] = pid_i
    print(f"[A] 完成：{n} 页，geo_title {len(title2id)}，重定向 {len(redirects)}", flush=True)

    # ---- Pass B：句子抽取 ----
    surf2cand = {}
    sentences = mentions = 0
    seen_sent = set()
    for pid, title, text in iter_pages(dump):
        if not text or REDIRECT_RE.match(text):
            continue
        body = strip_templates(text)
        for sent in SENT_SPLIT.split(body):
            if not (10 <= len(sent) <= 150):
                continue
            spans = []
            for m in LINK_RE.finditer(sent):
                target, surface = m.group(1), (m.group(2) or m.group(1))
                c = resolve(target, title2id, redirects, coords)
                if c is None:
                    continue
                lat, lon = c
                if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
                    continue
                spans.append({"start": m.start(), "end": m.end(),
                              "surface": surface, "gold_title": target,
                              "lat": lat, "lon": lon})
            if len(spans) < 1:
                continue
            h = hashlib.md5(sent.encode("utf-8")).hexdigest()
            if h in seen_sent:
                continue
            seen_sent.add(h)
            ok = all(sent[s["start"]: s["end"]].replace("[[", "").replace("]]", "")
                     .split("|")[-1] == s["surface"] for s in spans)
            if not ok:
                continue
            for s in spans:
                surf2cand.setdefault(s["surface"], {})[s["gold_title"]] = (
                    s["lat"], s["lon"])
            sentences += 1
            mentions += len(spans)
            with open(out_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(
                    {"id": f"zhwiki-{h[:12]}", "text": sent, "mentions": spans},
                    ensure_ascii=False) + "\n")

    candidates_out = {}
    n_ambiguous = 0
    for surf, cand in surf2cand.items():
        lst = [{"title": t, "lat": lat, "lon": lon} for t, (lat, lon) in cand.items()]
        if len(lst) >= 2:
            n_ambiguous += 1
        candidates_out[surf] = lst
    with open(os.path.join(OUT, "zhwiki_surface_candidates.json"), "w",
              encoding="utf-8") as fh:
        json.dump(candidates_out, fh, ensure_ascii=False, indent=1)
    stats = {
        "pages_scanned": n,
        "sentences": sentences,
        "mentions": mentions,
        "unique_surfaces": len(surf2cand),
        "ambiguous_surfaces": n_ambiguous,
        "geo_coord_entries": len(coords),
        "geo_titles": len(title2id),
    }
    with open(os.path.join(OUT, "build_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)
    print("STATS", json.dumps(stats, ensure_ascii=False), flush=True)
    print("=== ZHWIKI BUILD DONE ===", flush=True)


if __name__ == "__main__":
    main()
