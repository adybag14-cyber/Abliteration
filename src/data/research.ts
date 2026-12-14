import august from "../../sources/research/catalog-2026.json";
import september from "../../sources/research/catalog-2026-09.json";
import october from "../../sources/research/catalog-2026-10.json";
import november from "../../sources/research/catalog-2026-11.json";
import december from "../../sources/research/catalog-2026-12.json";
import fixes from "../../sources/research/citation-pins-2026-12-14.json";

// Preserve the archived source files; resolve display metadata separately.
const augustVersion: Record<string, number> = fixes.augustVersion;
const octoberAuthors: Record<string, string[]> = fixes.octoberAuthors;

export type ResearchPaper = {
  id: string; title: string; authors: string[]; published: string; category: string;
  area: string; url: string; snapshot: string; summary?: string; scope?: string;
  implication?: string; implementation?: string; version_url?: string;
  limitations?: string; code_status?: string;
};

export const researchPapers: ResearchPaper[] = [
  ...august.papers.map((paper) => ({
    ...paper, snapshot: august.snapshot_date,
    version_url: paper.url + "v" + augustVersion[paper.id],
  })),
  ...september.papers.map((paper) => ({ ...paper, snapshot: september.snapshot_date })),
  ...october.papers.map((paper) => ({
    ...paper, snapshot: october.snapshot_date,
    authors: octoberAuthors[paper.id] ?? paper.authors,
  })),
  ...november.papers.map((paper) => ({ ...paper, snapshot: november.snapshot_date })),
  ...december.papers.map((paper) => ({ ...paper, snapshot: december.snapshot_date })),
].sort((a, b) => b.published.localeCompare(a.published) || a.id.localeCompare(b.id));
export const researchSnapshots = ["All snapshots", december.snapshot_date, november.snapshot_date, october.snapshot_date, september.snapshot_date, august.snapshot_date];
export const latestResearchDate = december.snapshot_date;
export const latestResearchGuide = "docs/research-december-2026.md";
