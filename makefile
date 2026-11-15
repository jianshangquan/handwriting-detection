.PHONY: train train-fresh run clean

INPUT ?=

train:
	cd src && python3 train.py

train-fresh:
	rm -f output/model.pt output/train_state.pt
	cd src && python3 train.py

run:
	@if [ -z "$(INPUT)" ]; then \
		echo "Usage: make run INPUT=path/to/image.png"; \
		exit 1; \
	fi
	cd src && python3 main.py "$(abspath $(INPUT))"

clean:
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
