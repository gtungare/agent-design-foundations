"""Procedural memory learned from experience (in the spirit of Agent Workflow Memory).

After a task succeeds, the agent turns its trajectory into a reusable workflow:
concrete values from the task ("Union Square") become variables ("{location}").
The next similar task retrieves the workflow instead of rediscovering the steps,
and new workflows can build on old ones.

Only successful trajectories become workflows. A failed run becomes a short
lesson instead (in the spirit of Reflexion): a sentence about what went wrong,
retrieved next to the workflow the next time a similar task comes up.
"""
from dataclasses import dataclass, field

from part5_memory.embedding import cosine, embed


@dataclass
class Step:
    thought: str
    action: str                # e.g. "fill('search', 'Union Square')"


@dataclass
class Trajectory:
    task: str
    variables: dict[str, str]  # e.g. {"location": "Union Square"}
    steps: list[Step]
    success: bool


@dataclass
class Workflow:
    name: str
    template: str              # the task with values replaced by {variables}
    steps: list[Step]
    uses: list[str] = field(default_factory=list)   # workflows this one builds on
    successes: int = 1
    embedding: list[float] = field(default_factory=list, repr=False)

    def instantiate(self, **values: str) -> list[str]:
        return [s.action.format(**values) for s in self.steps]


def abstract(text: str, variables: dict[str, str]) -> str:
    """Replace concrete values with {placeholders}, longest value first."""
    for name, value in sorted(variables.items(), key=lambda kv: -len(kv[1])):
        text = text.replace(value, "{" + name + "}")
    return text


@dataclass
class Lesson:
    task: str
    text: str                  # e.g. "The zip code is on the result card, not in the URL."
    embedding: list[float] = field(default_factory=list, repr=False)


class WorkflowMemory:
    def __init__(self, min_similarity: float = 0.3) -> None:
        self.workflows: dict[str, Workflow] = {}
        self.lessons: list[Lesson] = []
        self.min_similarity = min_similarity

    def reflect(self, traj: Trajectory, lesson: str) -> Lesson | None:
        """Store a lesson from a failed run. Successful runs are learned as workflows instead."""
        if traj.success:
            return None
        task = abstract(traj.task, traj.variables)
        item = Lesson(task, abstract(lesson, traj.variables), embed(task))
        self.lessons.append(item)
        return item

    def lessons_for(self, task: str, k: int = 2) -> list[str]:
        q = embed(task)
        scored = sorted(((cosine(q, l.embedding), l.text) for l in self.lessons), reverse=True)
        return [t for s, t in scored[:k] if s >= self.min_similarity]

    def learn(self, name: str, traj: Trajectory) -> Workflow | None:
        """Induce a workflow from a successful trajectory. Failures are not learned."""
        if not traj.success:
            return None
        steps = [Step(abstract(s.thought, traj.variables), abstract(s.action, traj.variables))
                 for s in traj.steps]
        template = abstract(traj.task, traj.variables)
        if name in self.workflows:                     # seen before: reinforce, don't duplicate
            self.workflows[name].successes += 1
            return self.workflows[name]
        uses = [w.name for w in self.workflows.values()
                if len(w.steps) < len(steps)
                and [s.action for s in steps[:len(w.steps)]] == [s.action for s in w.steps]]
        wf = Workflow(name, template, steps, uses=uses, embedding=embed(template))
        self.workflows[name] = wf
        return wf

    def retrieve(self, task: str) -> Workflow | None:
        """Best-matching workflow for a new task, or None if nothing is close enough."""
        q = embed(task)
        scored = sorted(((cosine(q, w.embedding), w) for w in self.workflows.values()),
                        key=lambda p: p[0], reverse=True)
        if scored and scored[0][0] >= self.min_similarity:
            return scored[0][1]
        return None


if __name__ == "__main__":
    mem = WorkflowMemory()
    find = Trajectory(
        task="Show me Union Square on the map",
        variables={"location": "Union Square"},
        steps=[Step("To find Union Square, search for it on OpenStreetMap.",
                    "fill('search', 'Union Square')"),
               Step("Run the search.", "click('search-button')")],
        success=True)
    zip_code = Trajectory(
        task="Tell me the zip code of Central Park",
        variables={"location": "Central Park"},
        steps=[Step("To find Central Park, search for it on OpenStreetMap.",
                    "fill('search', 'Central Park')"),
               Step("Run the search.", "click('search-button')"),
               Step("The result card lists the zip code.", "send_msg_to_user(read('zip-code'))")],
        success=True)
    print("learned:", mem.learn("find_place", find).template)
    wf = mem.learn("get_zip_code", zip_code)
    print("learned:", wf.template, "| builds on:", wf.uses)
    failed = Trajectory(
        task="Tell me the zip code of Union Square",
        variables={"location": "Union Square"},
        steps=[Step("Search for Union Square.", "fill('search', 'Union Square')"),
               Step("The zip code should be in the URL.", "send_msg_to_user(read('url'))")],
        success=False)
    mem.reflect(failed, "The zip code is on the result card, not in the URL.")
    hit = mem.retrieve("What is the zip code of Golden Gate Park?")
    print("\nnew task -> workflow:", hit.name)
    for action in hit.instantiate(location="Golden Gate Park"):
        print("  ", action)
    print("lessons:", mem.lessons_for("What is the zip code of Golden Gate Park?"))
