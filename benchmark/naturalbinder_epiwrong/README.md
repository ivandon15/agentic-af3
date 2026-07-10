# naturalbinder_epiwrong

- Wrong-case rows: 90
- Unique query PDBs: 90
- Final natural_binder rows: 90

## Row Sources

row_source
pipeline_rank1                80
copied_from_natural_ala_db     8
pipeline_failed_or_missing     2

## Status

status
ok              79
no_candidate     8
error            2
self             1

## Error Rows

query_pdb       status                                                                                                 note            source_set case_ids
     8DNZ        error not represented in copied rows or successful pipeline output; likely query_no_peptide_chain_detected cyclic_vanilla_failed   8dnz_D
     8F17        error not represented in copied rows or successful pipeline output; likely query_no_peptide_chain_detected cyclic_vanilla_failed   8f17_D
     8G8A no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   8g8a_C
     8G8C no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   8g8c_C
     8G8N no_candidate                                                no protein-partner or small-molecule candidates found cyclic_vanilla_failed   8g8n_C
     8JGF no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   8jgf_L
     8OFG no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   8ofg_C
     8TMZ no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   8tmz_A
     9B0A no_candidate                                                no protein-partner or small-molecule candidates found cyclic_vanilla_failed   9b0a_C
     9G13 no_candidate                                                no protein-partner or small-molecule candidates found          linear_wrong   9g13_B
     9GLW         self                                                                                                      cyclic_vanilla_failed   9glw_B

