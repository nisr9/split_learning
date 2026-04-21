IMAGE_NAME ?= sl-exp
DOCKER_ENV ?=

DOCKER_RUN = docker run --rm $(DOCKER_ENV) -v $(PWD):/workspace -w /workspace $(IMAGE_NAME)
DOCKER_RUN_TTY = docker run --rm -it $(DOCKER_ENV) -v $(PWD):/workspace -w /workspace $(IMAGE_NAME)

.PHONY: docker-build docker-validate docker-shell docker-test docker-cli

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-validate:
	$(DOCKER_RUN) python -m sl_exp.cli validate-manifest configs/experiment_matrix.yaml

docker-shell:
	$(DOCKER_RUN_TTY) bash

docker-test:
	$(DOCKER_RUN) pytest

docker-cli:
	$(DOCKER_RUN) python -m sl_exp.cli $(ARGS)
