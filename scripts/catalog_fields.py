"""How complete the conference catalog is: records per source before and after grouping by conference, year and
title, and how many records hold each field. Reads data/conferences/papers.jsonl and its manifest from make
conferences, and writes artifacts/catalog_fields.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "data/conferences"
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = [json.loads(line) for line in (folder / "papers.jsonl").open() if line.strip()]
    openalex = [p for p in rows if str(p["id"]).startswith("W")]
    result = dict(
        records=len(rows),
        before_grouping={s: sum(x["records"] for x in manifest["sources"] if x["source"] == s)
                         for s in ("Official", "OpenAlex")},
        empty_editions=[[x["conference"], x["year"]] for x in manifest["sources"] if x["status"] != "fetched"],
        fields={f: sum(bool(p.get(f)) and bool(str(p.get(f)).strip()) for p in rows)
                for f in ("abstract", "authors", "doi")},
        openalex_id=len(openalex),
        official_and_openalex=sum(bool(p.get("official_url")) for p in openalex),
        openalex_only_aaai=sum(not p.get("official_url") and p["conference"] == "AAAI" for p in openalex),
        openalex_only_other=sum(not p.get("official_url") and p["conference"] != "AAAI" for p in openalex),
        collected_at=manifest["collected_at"])
    (ROOT / "artifacts/catalog_fields.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
