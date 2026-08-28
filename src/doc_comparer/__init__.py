"""Document Comparer — a parent LangGraph whose nodes are deep agents.

Two halves. The FRAMEWORK — config, model, skills, agent, renderer, and the
top half of graph — holds no domain words and is what you copy into a new
project. The APP — corpus, the bottom half of graph, agents/ — is the worked
example: a folder of PDFs, compared. `app.py` is the front end and `draw.py`
draws the flow; both live at the root.

Nothing is re-exported here on purpose. Every caller imports from the module
that owns the thing, so which half it came from is visible at the import line.
"""
