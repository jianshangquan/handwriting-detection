.PHONY: train run

INPUT ?=

train:
	cd src && python3 train.py

run:
	@if [ -z "$(INPUT)" ]; then \
		echo "Usage: make run INPUT=path/to/image.png"; \
		exit 1; \
	fi
	cd src && python3 main.py "$(abspath $(INPUT))"
