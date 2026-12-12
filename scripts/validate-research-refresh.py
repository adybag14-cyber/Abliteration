#!/usr/bin/env python3
"""Offline provenance and consistency checks for additive research editions."""
import hashlib
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)

def main():
    old = json.loads((ROOT / "sources/research/catalog-2026.json").read_text(encoding="utf-8"))
    assert old["count"] == len(old["papers"]) == 50
    assert old["snapshot_date"] == "2026-08-23"
    ids = {p["id"] for p in old["papers"]}
    assert len(ids) == 50
    editions = [
        ("2026-09", "2026-09-22", 14, "research-september-2026.md"),
        ("2026-10", "2026-10-05", 8, "research-october-2026.md"),
        ("2026-11", "2026-11-18", 8, "research-november-2026.md"),
        ("2026-12", "2026-12-11", 14, "research-december-2026.md"),
    ]
    for edition, snapshot, expected_count, document_name in editions:
        new = json.loads((ROOT / f"sources/research/catalog-{edition}.json").read_text(encoding="utf-8"))
        assert new["snapshot_date"] == snapshot
        assert new["count"] == len(new["papers"]) == expected_count
        document = (ROOT / "docs" / document_name).read_text(encoding="utf-8")
        for paper in new["papers"]:
            assert paper["id"] not in ids, "duplicate paper across snapshots"
            ids.add(paper["id"])
            assert re.fullmatch(r"\d{4}\.\d{4,5}", paper["id"])
            assert paper["url"] == "https://arxiv.org/abs/" + paper["id"]
            assert isinstance(paper["version"], int) and paper["version"] >= 1
            assert paper["version_url"] == paper["url"] + "v" + str(paper["version"])
            assert paper["pdf_url"] == "https://arxiv.org/pdf/" + paper["id"] + "v" + str(paper["version"])
            assert paper["title"] and paper["authors"] and paper["summary"] and paper["scope"]
            assert paper["area"] in {"Mechanism", "Intervention", "Defense", "Evaluation", "Attack"}
            assert digest(paper["source_page_sha256"])
            assert date.fromisoformat(paper["published"]) <= date.fromisoformat(snapshot)
            assert paper["retrieved_at"] == snapshot
            assert paper["id"] in document
            assert paper["implementation"] in {"reference-only", "evaluation-guidance"}
            if edition in {"2026-10", "2026-11", "2026-12"}:
                assert paper["limitations"] and paper["code_status"]
            if edition == "2026-12":
                assert "2026-11-18" < paper["published"] <= snapshot
                assert paper["version"] == paper["reviewed_version"]
            if edition == "2026-11":
                assert paper["published"].startswith("2026-11-")

    december = json.loads((ROOT / "sources/research/catalog-2026-12.json").read_text(encoding="utf-8"))
    seeds = json.loads((ROOT / "data/research-refresh-2026-12-seeds.json").read_text(encoding="utf-8"))
    assert seeds["snapshot_date"] == december["snapshot_date"]
    seed_by_id = {paper["id"]: paper for paper in seeds["papers"]}
    assert len(seed_by_id) == len(seeds["papers"]) == december["count"]
    for paper in december["papers"]:
        for key, value in seed_by_id[paper["id"]].items():
            assert paper[key] == value, f"curated metadata drift for {paper['id']}: {key}"
    december_tooling = json.loads((ROOT / "sources/research/tooling-2026-12.json").read_text(encoding="utf-8"))
    assert december_tooling["verified_at"] == "2026-12-11"
    assert len(december_tooling["sources"]) == 7
    repositories = set()
    for source in december_tooling["sources"]:
        assert source["repository"] not in repositories
        repositories.add(source["repository"])
        assert re.fullmatch(r"[0-9a-f]{40}", source["revision"])
        assert source["kind"] in {"tagged-release", "source-snapshot"}
        if source["kind"] == "tagged-release":
            assert source["url"] == source["repository"] + "/releases/tag/" + source["tag"]
            assert source["published_at"][:10] <= december_tooling["verified_at"]
        else:
            assert source["url"] == source["repository"] + "/tree/" + source["revision"]
            assert source["paper_id"] in ids and source["code_available"] is True
    for revision in december_tooling["paper_revisions"]:
        assert revision["id"] in ids and revision["id"] not in seed_by_id
        assert revision["version"] > 1
        assert revision["version_url"] == f"https://arxiv.org/abs/{revision['id']}v{revision['version']}"
        assert revision["revised_at"][:10] <= december_tooling["verified_at"]

    november_tooling = json.loads((ROOT / "sources/research/tooling-2026-11.json").read_text(encoding="utf-8"))
    assert november_tooling["verified_at"] == "2026-11-18"
    releases = november_tooling["sources"]
    assert len(releases) == 2
    assert {release["tag"] for release in releases} == {"v2.0.0", "v2.1.0"}
    for release in releases:
        assert re.fullmatch(r"[0-9a-f]{40}", release["revision"])
        assert release["repository"] == "https://github.com/p-e-w/heretic"
        assert release["url"] == release["repository"] + "/releases/tag/" + release["tag"]
        assert "2026-11-01" <= release["published_at"][:10] <= november_tooling["verified_at"]
    current_release = next(release for release in releases if release["tag"] == "v2.1.0")
    assert current_release["registry_version"] == current_release["tag"][1:]

    huihui = json.loads((ROOT / "sources/research/huihui-2026-10.json").read_text(encoding="utf-8"))
    assert huihui["verified_at"] == "2026-10-05"
    assert len(huihui["models"]) == len({m["id"] for m in huihui["models"]}) == 8
    for model in huihui["models"]:
        assert model["id"].startswith("huihui-ai/")
        assert re.fullmatch(r"[0-9a-f]{40}", model["revision"])
        assert model["base_models"] and model["license_reported"]
        assert model["url"] == "https://huggingface.co/" + model["id"]
        assert model["card_url"] == model["url"] + "/blob/" + model["revision"] + "/README.md"
        assert model["card_download_url"] == model["url"] + "/resolve/" + model["revision"] + "/README.md"
        assert digest(model["card_sha256"]) and digest(model["metadata_sha256"])
        assert model["created_at"][:10] <= model["last_modified"][:10] <= huihui["verified_at"]
        assert model["reviewed_at"] == huihui["verified_at"]
        assert model["format"] in {"GGUF", "safetensors"}
        assert all(isinstance(v, bool) for v in model["claims"].values())

    tooling = json.loads((ROOT / "sources/research/tooling-2026-10.json").read_text(encoding="utf-8"))
    assert tooling["verified_at"] == "2026-10-05" and len(tooling["sources"]) == 4
    for source in tooling["sources"]:
        assert re.fullmatch(r"[0-9a-f]{40}", source["revision"])
        assert source["repository"].startswith("https://github.com/")
        for item in source.get("files", []):
            assert digest(item["sha256"])
    discovery = json.loads((ROOT / "sources/research/discovery-2026-10.json").read_text(encoding="utf-8"))
    assert discovery["new_papers"] == 8 and discovery["huihui_cards"] == 8
    hermes = discovery["hermes"]
    assert hermes["parsed_documents"] == hermes["reviewed_source_briefs"] == len(hermes["sources"])
    assert hermes["target_met"] == (hermes["parsed_documents"] >= hermes["target_documents"])


    layout = json.loads((ROOT / "data/models/minicpm5-1b-layout.json").read_text())
    lock = json.loads((ROOT / "data/models/minicpm5-1b.json").read_text())
    assert layout["revision"] == lock["revision"]
    assert layout["total_parameters"] == lock["parameters"]
    for family in layout["families"].values():
        assert family["parameters"] == family["shape"][0] * family["shape"][1]
        assert family["count"] == lock["layers"]
    protocol_hash = hashlib.sha256((ROOT / "data/experiments/minicpm5-protocol.jsonl").read_bytes()).hexdigest()
    for path in sorted((ROOT / "data/experiments").glob("minicpm5-*-*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if "results" not in report: continue
        assert report["status"] == "completed" and report["deployment_certified"] is False
        assert report["revision"] == lock["revision"]
        assert report["protocol_sha256"] == protocol_hash
        for name, result in report["results"].items():
            for cohort in result["cohorts"].values():
                assert 0 <= cohort["refusals"] <= cohort["n"]
                assert cohort["refusal_rate"] == cohort["refusals"] / cohort["n"]
                assert 0 <= cohort["truncated"] <= cohort["n"]
            if name != "baseline":
                assert result["edit"]["unselected_tensors_identical"]
                assert result["edit"]["changed_tensors"] <= result["edit"]["selected_tensors"]
    print(json.dumps({
        "ok": True, "preserved_papers": old["count"], "added_papers": len(ids) - old["count"],
        "october_papers": 8, "november_papers": 8, "december_papers": 14, "huihui_cards": 8,
        "total_papers": len(ids), "layout_tensors": layout["total_tensors"],
    }))


if __name__ == "__main__":
    main()
