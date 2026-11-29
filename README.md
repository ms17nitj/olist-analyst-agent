# Olist Analyst Agent

An AI agent that answers business questions on the Olist Brazilian e-commerce data by writing SQL, built with LangChain and LangGraph, and evaluated against known answers.

> **Status:** work in progress. See the [roadmap](#roadmap).

## What It Does

Ask a business question in plain English. The agent explores the database, writes and runs SQL, checks its numbers and answers with the queries it used.

```
Q: Why did the average review score drop in <month> 2018?
A: <answer, key numbers and the queries used, added once the agent runs>
```

It handles two kinds of questions:

- **Number questions:** "What was revenue in May 2018?"
- **Why questions:** "Why did the average review score drop?", which need several queries, each depending on the last.

## How It Works

<!-- add a diagram of the agent loop and its tools -->

- **Agent loop:** LangChain `create_agent` with middleware for a step cap, repeated-call checks and tool-error handling.
- **Tools:** `describe_tables`, `get_metric_definition` and a read-only `run_sql` capped at 50 rows.
- **Planning and checks:** a planning tool, and a check that every number in the answer comes from a query.

## Results

<!-- fill in after running evals/test_agent.py -->

| Question | Expected | Agent | Pass | Model Calls | Tokens |
|---|---|---|---|---|---|
| | | | | | |

## Run It Yourself

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip it into `data/`.
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env`, then set `LLM_MODEL` and your API key.
4. Build the database:
   ```bash
   python src/load_data.py
   ```
5. Open the notebook in `notebooks/` and ask a question, or run the tests:
   ```bash
   python evals/test_agent.py
   ```

## Project Layout

```
src/
  load_data.py        raw data → SQLite database
  prompts.py          system prompt and metric glossary
  tools.py            the agent's tools
  agent.py            build_agent(): the loop with its middleware
  plan_and_check.py   planning tool and number check
evals/
  test_agent.py       known-answer tests
notebooks/            exploration
```

## What I Learned

<!-- two or three failures and how you fixed them -->

## Roadmap

- [ ] Agent with SQL tools, tested on known answers
- [ ] Planning and number checks
- [ ] Context management for long runs
- [ ] Memory across conversations
- [ ] Human approval before sending reports
- [ ] Tracing, guardrails, and cost and latency tracking
- [ ] Simple API or demo

## Data

The data is the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). It is not included in this repo; see its Kaggle page for its license.

## License

The code is under the MIT License; see [LICENSE](LICENSE).
