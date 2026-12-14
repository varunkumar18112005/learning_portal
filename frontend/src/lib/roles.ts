/** Target roles a learner can pick, and the learning track each one follows. */
export const ROLES = [
  { value: "ai_engineer", label: "AI Engineer", track: "ai-engineer" },
  { value: "ml_engineer", label: "ML Engineer", track: "ai-engineer" },
  { value: "genai_engineer", label: "Generative AI Engineer", track: "ai-engineer" },
  { value: "data_scientist", label: "Data Scientist", track: "ai-engineer" },
  { value: "applied_scientist", label: "Applied Scientist", track: "ai-engineer" },
  { value: "data_analyst", label: "Data Analyst", track: "data-analyst" },
] as const;

export const TRACK_TITLES: Record<string, string> = { "ai-engineer": "AI Engineer", "data-analyst": "Data Analyst" };

export function roleLabel(value: string | undefined): string {
  return ROLES.find((r) => r.value === value)?.label ?? value ?? "";
}
