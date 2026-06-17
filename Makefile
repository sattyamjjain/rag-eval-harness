.PHONY: install run run-stub validate test clean

install:
	pip install -r requirements.txt

run:
	python run.py

run-stub:
	python run.py --no-llm

validate:
	python validate.py

test:
	pytest -q

clean:
	rm -f retrieval.json automated_scores.json llm_review.json llm_calls.jsonl \
	      failure_taxonomy.json recommendation.json recommendation.md review_report.md
	rm -rf __pycache__ evaluator/__pycache__ tests/__pycache__ .pytest_cache
