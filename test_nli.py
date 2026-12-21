"""Self-check: the NLI model separates a supported answer from an unsupported one."""
from transformers import pipeline

from nli_verify import MODEL, entail_prob, hypothesis

nli = pipeline("text-classification", model=MODEL, device=-1)
p = "The Eiffel Tower was completed in 1889 and stands in Paris, France."
yes = entail_prob(nli, p, hypothesis("When was the Eiffel Tower completed?", "1889"))
no = entail_prob(nli, p, hypothesis("Who designed the Eiffel Tower?", "Gustave Eiffel"))  # true, but not in the passage
wrong = entail_prob(nli, p, hypothesis("When was the Eiffel Tower completed?", "1925"))
assert yes > 0.8 and no < 0.5 and wrong < 0.2, (yes, no, wrong)
print(f"ok: supported {yes:.2f}, not in passage {no:.2f}, contradicted {wrong:.2f}")

# joint premise (nli_verify --joint): a two-hop answer is entailed only when both passages are read together
p1, p2 = "Tomas Vell was born in Harrowgate.", "Harrowgate is a town in the kingdom of Estoria."  # made-up, so no world knowledge helps
h2 = hypothesis("In which kingdom was Tomas Vell born?", "Estoria")
single, joint = max(entail_prob(nli, p, h2) for p in (p1, p2)), entail_prob(nli, " ".join([p1, p2]), h2)
print(f"two-hop: best single passage {single:.2f}, joint {joint:.2f}")
assert joint > 0.5 and joint > single, (single, joint)
