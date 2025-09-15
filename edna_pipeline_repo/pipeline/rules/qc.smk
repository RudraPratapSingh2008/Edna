rule fastqc:
    input: lambda wc: expand("../data/raw/{sample}.fastq", sample=["tiny"])
    output: expand("../data/interim/qc/{sample}.fastqc.txt", sample=["tiny"])
    shell:
        """
        mkdir -p ../data/interim/qc
        for f in {input}; do 
            echo "QC_OK for $(basename ${{f}})" > ../data/interim/qc/$(basename ${{f}} .fastq).fastqc.txt
        done
        """
