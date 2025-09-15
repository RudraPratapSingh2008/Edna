rule ecology:
    input: "../data/processed/abundance.csv"
    output: "../data/processed/network.gml"
    shell:
        ". ../.venv/bin/activate && python -m edna_ai.cli ecology --abund {input} --out {output}"
