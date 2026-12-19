"""Frozen scoring request for reproducibility of the 128-token archives."""
RUBRIC="""Review the 32 independent short English paragraphs below. Treat each as a separate children's story. Invented names are allowed. Score each on its own merits, with no comparison to adjacent texts. Be strict and look for failures. Three binary ratings in this order, 1 only if satisfied, 0 if not or uncertain.
G: All sentences are complete, grammatical and readable English.
C: A continuing subject or object, sensible references and internally consistent events, places and actors. Reject contradictions and unsupported jumps.
P: The events go somewhere. A discernible setup leads to a meaningful development and resolution or closing observation.
Return exactly 32 lines. Each line contains the supplied two-digit number, one space and three digits GCP (e.g. 04 101). No commentary or Markdown.
"""
