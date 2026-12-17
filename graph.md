```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	check_input(check_input)
	call_tool(call_tool)
	rewrite_query(rewrite_query)
	search_db(search_db)
	generate_answer(generate_answer)
	check_answer(check_answer)
	fallback_answer(fallback_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> check_input;
	generate_answer --> check_answer;
	fallback_answer --> __end__;
	check_input -.->|direct| generate_answer;
	check_input -.->|rag| rewrite_query;
	check_input -.->|tool| call_tool;
	call_tool --> generate_answer;
	rewrite_query --> search_db;
	search_db --> generate_answer;
	check_answer -.->|fallback_answer| fallback_answer;
	check_answer -.->|generate_answer| generate_answer;
	check_answer -.->|end| __end__;
```