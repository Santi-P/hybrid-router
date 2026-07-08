IMAGE ?= hybrid-router:dev

.PHONY: run judge build docker-run

run:            ## answer the practice tasks locally, print token breakdown
	python3 harness/run_practice.py

judge:          ## grade the latest run with the LLM judge
	python3 harness/judge.py

build:          ## build the linux/amd64 image (required by the judging VM)
	docker buildx build --platform linux/amd64 -t $(IMAGE) --load .

docker-run:     ## run the container against the practice tasks, like the harness does
	mkdir -p out
	docker run --rm --platform linux/amd64 \
		-v $(PWD)/data/practice_tasks.json:/input/tasks.json:ro \
		-v $(PWD)/out:/output \
		--env-file .env \
		$(IMAGE)
	cat out/results.json
