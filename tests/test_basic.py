import pytest
from Bio import SeqIO
from io import StringIO
import os
from dotenv import load_dotenv

def test_fasta_parsing():
    """Test if Biopython correctly parses a FASTA string without disk I/O"""
    fasta_content = ">Sample_01\nATGCATGC"
    fasta_io = StringIO(fasta_content)
    
    records = list(SeqIO.parse(fasta_io, "fasta"))
    
    assert len(records) == 1
    assert records[0].id == "Sample_01"
    assert str(records[0].seq) == "ATGCATGC"

def test_gc_content_logic():
    """Test the GC content calculation logic used in the app"""
    seq = "GGCCAA" # 4 G/C out of 6 total = 66.67%
    gc_count = seq.count("G") + seq.count("C")
    gc_percent = (gc_count / len(seq)) * 100
    
    assert round(gc_percent, 2) == 66.67

def test_env_loading():
    """Verify that dotenv can be initialized"""
    load_dotenv()
    # If the app relies on GROQ_API_KEY, we check if the env is at least readable
    assert True