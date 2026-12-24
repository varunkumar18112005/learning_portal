export type MasteryLevel = "not_started" | "learning" | "practicing" | "proficient" | "mastered";
export type Difficulty = "beginner" | "intermediate" | "advanced" | "research";

export interface User {
  id: number;
  email: string;
  name: string;
  role: string;
  profile: {
    skill_level: Difficulty;
    target_role: string;
    needs_goal: boolean;
    track: "ai-engineer" | "data-analyst";
    schedule_months: number;
    weekly_goal_hours: number;
    start_date: string;
    preferred_difficulty: Difficulty;
    theme: "dark" | "light";
  };
}

export interface TopicSummary {
  slug: string;
  title: string;
  has_lesson: boolean;
  alias_of: string | null;
  minutes: number;
  mastery: MasteryLevel;
  score: number;
}

export interface ModuleSummary {
  slug: string;
  track: "ai-engineer" | "data-analyst";
  title: string;
  description: string;
  icon: string;
  order: number;
  topic_count: number;
  lesson_count: number;
  progress: number;
  chapters: { title: string; topics: TopicSummary[] }[];
}

export interface TopicRef {
  slug: string;
  title: string;
  has_lesson: boolean;
}

export interface LessonSection {
  key: string;
  title: string;
  body: string;
}

export interface TopicDetail {
  redirect?: string;
  slug: string;
  title: string;
  chapter: string;
  module: { slug: string; title: string };
  minutes: number;
  has_lesson: boolean;
  mastery: MasteryLevel;
  score: number;
  progress: { sections_read: string[]; completed: boolean; time_spent_seconds: number };
  prev: TopicRef | null;
  following: TopicRef | null;
  lesson: null | {
    summary: string;
    difficulty: Difficulty;
    tags: string[];
    prerequisites: TopicRef[];
    visualizations: string[];
    next: TopicRef | null;
    sections: LessonSection[];
    practice: { q: string; solution: string }[];
    interview: { q: string; a: string }[];
    has_quiz: boolean;
  };
}

export interface QuizQuestion {
  id: number;
  kind: "mcq" | "numeric" | "text";
  prompt: string;
  options: string[];
}

export interface QuizResult {
  score: number;
  correct: number;
  total: number;
  mastery: MasteryLevel;
  mastery_score: number;
  revise: string[];
  results: { id: number; prompt: string; given: unknown; correct: boolean; expected: unknown; explanation: string }[];
}

export interface ProjectSummary {
  slug: string;
  title: string;
  tier: string;
  summary: string;
  stack: string[];
  duration?: string;
  milestones_total: number;
  milestones_done: number;
}

export interface Milestone {
  key: string;
  title: string;
  description: string;
  checkpoints: string[];
  completed: boolean;
  notes: string;
  completed_at: string | null;
}

export interface ChallengeSummary {
  slug: string;
  title: string;
  category: string;
  difficulty: "easy" | "medium" | "hard";
  language: "python" | "sql";
  tags: string[];
  status: "new" | "attempted" | "solved";
}

export interface TestCase {
  name?: string;
  code?: string; // python: an assertion-style expression or statements
  call?: string; // python: expression evaluated and compared to expected
  expected?: unknown;
  query_check?: string; // sql
}

export interface Challenge extends Omit<ChallengeSummary, "status"> {
  topic: string | null;
  description: string;
  examples: { input: string; output: string; explanation?: string }[];
  constraints: string[];
  hints: string[];
  starter: string;
  tests: TestCase[];
  solution: string;
  explanation: string;
  setup?: string; // sql schema/data or python setup
  expected_rows?: unknown[][];
  packages?: string[];
  submissions: { passed: number; total: number; status: string; created_at: string; code: string }[];
}

export interface InterviewQuestion {
  id: number;
  slug: string;
  category: string;
  category_title: string;
  subcategory: string;
  difficulty: string;
  kind: string;
  question: string;
  related_topic: string | null;
  roles: string[];
  answer?: string;
  key_points?: string[];
  details?: Record<string, unknown>;
}

export interface Evaluation {
  score: number;
  method: "rubric";
  strengths: string[];
  missing: string[];
  feedback: string;
  model_answer: string;
}
