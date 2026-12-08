"""patientmatch - privacy-preserving patient identity resolution.

Pipeline: normalise -> encode (keyed Bloom filters) -> block (MinHash-LSH +
exact keyed blocks) -> compare -> score (Fellegi-Sunter, EM-fitted) ->
guard (domain rules) -> cluster (constrained average linkage).
"""
__version__ = "0.3.0"
