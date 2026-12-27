.PHONY: install run test compile clean

# Install project dependencies
install:
	python -m pip install -r requirements.txt

# Launch the Gradio application
run:
	python app.py

# Compile Python files to check syntax
compile:
	python -m compileall app.py tasks models eval

# Run the evaluation benchmarks
test:
	python eval/bench.py
	python eval/bench_sentiment.py
	python eval/bench_next_word.py

# Remove Python cache files
clean:
	powershell -Command "Get-ChildItem -Path . -Directory -Filter __pycache__ -Recurse | Remove-Item -Recurse -Force"