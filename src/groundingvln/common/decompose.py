import json
from typing import Any, Dict, Optional


def decomposition_prompt(
    instruction: str,
    feedback: Optional[str] = None,
    previous_decomposition: Optional[Dict[str, Any]] = None,
) -> str:
    feedback_block = ""
    if feedback:
        feedback_block = (
            "\nYour previous attempt violated these rules:\n"
            f"{feedback}\n"
            "Produce corrected JSON that fixes every issue above.\n"
        )
    previous_decomposition_block = ""
    if isinstance(previous_decomposition, dict):
        previous_decomposition_block = (
            "\nPrevious decomposition JSON to revise:\n"
            "```json\n"
            f"{json.dumps(previous_decomposition, ensure_ascii=False, indent=2)}\n"
            "```\n"
            "Revise the previous JSON instead of starting from scratch. Split, merge, "
            "or adjust checklist items so every subtask satisfies all rules below.\n"
        )
    return f"""
Here is a visual language navigation instruction. The agent only needs to move to the designated position according to the instruction and does not operate any object.
Decompose the following navigation instruction. Break down a complex instruction into multiple subtasks in sequence.
The decomposition principle requires ensuring each subtask has a clear completion condition(end position); otherwise, it cannot be an independent subtask and you can combine multiple subtasks into one subtask if necessary.
Each subtask should have clear explicit objects/places/turning actions when the instruction provides them. Under the above condition, each sub-task should be as small as possible.
**You can only split and merge based on the original instructions, and must not alter the original expression.** Do not add any additional explanations.
For example, only "walk through the hallway" lacks a clear end position and should therefore be merged with subsequent subtasks until it's clear.
Additionally, for each subtask, extract a checklist of the key turning actions AND objects/locations involved.


Checklist rules for "key_objects_or_locations":
- The checklist MUST include BOTH the turning actions AND the key objects/places of the subtask, listed in the order they appear.
- Represent every turning action with a normalized phrase: "turn", "turn left", "turn right", or "turn around". Use "turn" when the instruction asks for a turn/corner but does NOT explicitly say left, right, around, back, or 180 degrees. Do NOT infer a left/right direction from the image, route shape, commonsense, or future path. Map the explicit wording "turn round" to "turn around". Use "turn around" only for a large reversal explicitly described in the text. Map wordings like "turn hard left" / "turn tight left" / "veer left" to "turn left" (and the right-hand equivalents to "turn right").
- Only add a turning action when the subtask text explicitly asks for a turn.
- Keep object/place items as complete phrases taken from the instruction.
- Count distinct object/place names by default, but treat explicit quantities as multiple physical instances. For example, "2 doors" / "two doors" must be represented as ["door", "door"] and counts as 2 distinct door instances.
- Do NOT use a standalone spatial/directional word as an object/place item, such as "top", "bottom", "left", "right", "front", "back", "ahead", "straight", "up", or "down". If the text only gives such a word, either attach it to a concrete landmark phrase already present in the instruction or merge the subtask with an adjacent one so the checklist has real landmarks.
- Each subtask should normally have 2 to 3 total `key_objects_or_locations` items after normalization. NEVER omit an explicit turn left/right/around to satisfy this limit: include every explicit directional turn in source order. If including all explicit directional turns makes the total exceed 3 while there are at most 3 object/place items, keep the complete checklist. Otherwise split into smaller exact-substring subtasks with clear completion conditions.

Return JSON in the exact form:
```json
{{
  "draft": ["...", "...", ...],
  "self-check": "No more than 5 sentences.",
  "subtasks": [
    {{
      "subtask": "...",
      "key_objects_or_locations": ["turn left", "dining area", ...]
    }},
    ...
  ]
}}
```

Example:
Instruction: turn hard left toward dining area. walk past kitchen towards the living room. turn tight by couch and walk down hallway and turn left and go into the louge.
Output:
```json
{{
  "draft": ["Split on sentence boundaries and explicit turns; merge fragments without a clear end position."],
  "self-check": "Every subtask is an exact substring; each checklist has its turns plus explicit landmarks.",
  "subtasks": [
    {{"subtask": "turn hard left toward dining area.", "key_objects_or_locations": ["turn left", "dining area"]}},
    {{"subtask": "walk past kitchen towards the living room.", "key_objects_or_locations": ["kitchen", "living room"]}},
    {{"subtask": "turn tight by couch and walk down hallway", "key_objects_or_locations": ["turn", "couch", "hallway"]}},
    {{"subtask": "turn left and go into the louge.", "key_objects_or_locations": ["turn left", "louge"]}}
  ]
}}
```

SELF-CHECK BEFORE OUTPUT:
- For every subtask, verify `subtask` is an exact substring of the original instruction.
- **Count distinct and explicit objects/places/scenes/turning actions in each `subtask`; explicit quantity phrases such as "two doors" count as multiple physical instances. The count should be between 2 and 3 inclusive, except that every explicit turn left/right/around MUST be retained in source order even when this makes the total larger than 3.**
- If a subtask violates rules, MERGE it with adjacent subtasks until it satisfies all rules.
- Ensure `key_objects_or_locations` lists the required turning actions (normalized) and the objects/places found in the subtask, in order.
- If the subtask says only "turn the corner", "turn tight", "turn by/at X", or any other turn without an explicit direction, output "turn" rather than "turn left" or "turn right".
- Reject standalone spatial/directional checklist items such as "top", "bottom", "left", or "right"; they are not valid key objects/places by themselves.
{feedback_block}
{previous_decomposition_block}
Instruction: {instruction}
""".strip()
