.PHONY: install test lint format smoke train resume eval tune reproduce run-vanilla run-adversarial run-augmix run-robustaugmix run-rtda docker-build docker-smoke

# Override to use another dataset, e.g. make train CONFIG=experiments/configs/xray.yaml
CONFIG ?= experiments/configs/rtda_cifar10.yaml
REPRODUCE_CONFIG ?= experiments/configs/reproduce.yaml

install:
	pip install -r requirements.txt

test:
	pytest -v

lint:
	black --check src experiments tests
	isort --check-only src experiments tests

format:
	black src experiments tests
	isort src experiments tests

smoke:
	python experiments/train.py --config experiments/configs/smoke.yaml

train:
	python experiments/train.py --config $(CONFIG) $(TRAIN_FLAGS)

resume:
	python experiments/train.py --config $(CONFIG) --resume $(CHECKPOINT) $(RESUME_FLAGS) $(TRAIN_FLAGS)

run-vanilla:
	python experiments/train.py --config experiments/configs/vanilla_cifar10.yaml

run-adversarial:
	python experiments/train.py --config experiments/configs/adversarial_cifar10.yaml

run-augmix:
	python experiments/train.py --config experiments/configs/augmix_cifar10.yaml

run-robustaugmix:
	python experiments/train.py --config experiments/configs/robustaugmix_cifar10.yaml

run-rtda:
	python experiments/train.py --config experiments/configs/rtda_cifar10.yaml

eval:
	python experiments/eval.py --config $(CONFIG)

tune:
	python experiments/tune_jsd_weight.py --config $(CONFIG) $(TUNE_FLAGS)

reproduce:
	python experiments/reproduce.py --config $(REPRODUCE_CONFIG)

docker-build:
	docker build -t rtda-cpu .

docker-smoke:
	docker run --rm -v "$(PWD):/workspace" rtda-cpu make smoke
