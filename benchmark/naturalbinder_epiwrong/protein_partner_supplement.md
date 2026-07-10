# Protein-partner supplement for naturalbinder_epiwrong

Existing `natural_binder.csv` is unchanged. These files add a protein-partner-first view without deleting small-molecule rank1 rows.

- Final query PDBs: 90
- Queries with any protein-partner candidate: 62
- Queries whose current final rank1 is small_molecule: 40
- Current small_molecule rank1 rows that also have a protein-partner candidate: 22

## Added files

- `best_protein_partner.csv`: best protein-partner candidate per query where available.
- `rank1_prefer_protein.csv`: one row per query; uses best protein-partner when available, otherwise original rank.
- `natural_binder_with_best_protein.csv`: original `natural_binder.csv` plus `best_protein_*` columns.

## Selection rule for best protein-partner

For each query, filter `combined_pipeline_summary.csv` to `candidate_group == protein` and non-empty `found_pdb`, then sort by:

1. `confirmed == True` first
2. smaller `min_dist`
3. smaller `rmsd`
4. smaller `resolution_A`

## Current small-molecule rank1 rows with protein-partner available

query_pdb found_pdb candidate_group status
     24HR      7O70  small_molecule     ok
     7EGR      8QTL  small_molecule     ok
     7N0W      3WTH  small_molecule     ok
     7N43      7PDR  small_molecule     ok
     7UXP      8XR5  small_molecule     ok
     7UXQ      8XR5  small_molecule     ok
     7YV1      6B0V  small_molecule     ok
     8AAA      7Z8O  small_molecule     ok
     8CV4      8YMG  small_molecule     ok
     8DNX      8DO1  small_molecule     ok
     8IA5      2N06  small_molecule     ok
     8JJS      7O70  small_molecule     ok
     8TOQ      8BYJ  small_molecule     ok
     8TOR      8B9P  small_molecule     ok
     8TOT      8BN1  small_molecule     ok
     9FBI      9Q9D  small_molecule     ok
     9GLU      6B0V  small_molecule     ok
     9J8T      9VS1  small_molecule     ok
     9MPI      9P34  small_molecule     ok
     9MXK      7ZA7  small_molecule     ok
     9N9N      9E9I  small_molecule     ok
     9PU1      3RS5  small_molecule     ok
