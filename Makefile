.PHONY: run test bench docker-build docker-run

run:
	python -m src.main --accounts 50 --days 504 --seed 42 --verify-invariants

test:
	python -m unittest discover -s tests -v

bench:
	python -m src.benchmark

docker-build:
	docker build -t yubi-autonomous-pms:latest .

docker-run:
	docker run --rm yubi-autonomous-pms:latest
