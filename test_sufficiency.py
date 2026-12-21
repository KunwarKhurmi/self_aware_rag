"""Self-check for sufficiency.py: needs Ollama running with qwen2.5:7b."""
import sufficiency as suff_mod
from sufficiency import sufficiency

# top-up: 2 earlier yes votes out of 3, plus 2 new votes (stubbed: yes, no) -> 3/5, and only the new votes are asked
calls = []
real_chat, suff_mod.chat = suff_mod.chat, lambda m, p, t: calls.append(t) or {"sufficient": len(calls) == 1}
assert sufficiency("stub", "q", ["p"], 5, done=3, done_yes=2) == 3 / 5 and calls == [0.7, 0.7]
suff_mod.chat = real_chat

P = ("The Normans were descended from Norse raiders who settled in Normandy in the 10th century. "
     "Their leader Rollo swore fealty to King Charles III of West Francia in 911.")

answerable = sufficiency("qwen2.5:7b", "Who did Rollo swear fealty to?", [P], 3)
near_miss = sufficiency("qwen2.5:7b", "Who did Rollo swear fealty to in 1066?", [P], 3)  # year not in passage
off_topic = sufficiency("qwen2.5:7b", "What is the boiling point of mercury?", [P], 3)
print(f"answerable={answerable:.2f} near_miss={near_miss:.2f} off_topic={off_topic:.2f}")
assert answerable >= 2 / 3 and near_miss <= 1 / 3 and off_topic == 0
print("ok")
