Checking two molecular datasets for overlap
===========================================

Before evaluating a model on another dataset, check whether any query
structures already occur in the reference set. The strings below include
two spellings of SAMPL7 compound SM25, a pair of lactic acid enantiomers,
and acetic acid as an unrelated control. The reference set is a teaching
example. SM25 was not present in the original logD training dataset.

Use the same salt, charge and fragment policy for both datasets before
this comparison. For ordinary small-molecule SMILES, canonical isomeric
SMILES provide a strict match within one RDKit version. The first block
of a standard InChIKey provides a broader screening key: stereoisomers,
isotopic variants and some tautomeric forms can share it. A match on that
block alone flags a pair for inspection. Keep both record IDs and their
measurements separate.

.. doctest::

   >>> from collections import defaultdict
   >>> from rdkit import Chem
   >>> def keys(smiles):
   ...     mol = Chem.MolFromSmiles(smiles)
   ...     if mol is None or not mol.GetNumAtoms():
   ...         raise ValueError(f"Invalid or empty structure: {smiles!r}")
   ...     key = Chem.MolToInchiKey(mol)
   ...     if not key:
   ...         raise ValueError(f"Standard InChIKey unavailable: {smiles!r}")
   ...     return Chem.MolToSmiles(mol, isomericSmiles=True), key.split("-")[0]
   >>> reference = {
   ...     "SM25": "O=C(NS(C1=CC=CC=C1)(=O)=O)CCC2=CC=CC=C2",
   ...     "lactic-acid-A": "C[C@H](O)C(=O)O",
   ... }
   >>> query = {
   ...     "alternate-SM25": "O=C(CCc1ccccc1)NS(=O)(=O)c1ccccc1",
   ...     "lactic-acid-B": "C[C@@H](O)C(=O)O",
   ...     "acetic-acid": "CC(=O)O",
   ... }
   >>> def overlap(reference, query):
   ...     by_block = defaultdict(list)
   ...     for ref_id, smiles in reference.items():
   ...         strict, block = keys(smiles)
   ...         by_block[block].append((ref_id, strict))
   ...     for query_id, smiles in query.items():
   ...         strict, block = keys(smiles)
   ...         for ref_id, ref_strict in by_block.get(block, ()):
   ...             match = "canonical match" if strict == ref_strict else "review"
   ...             yield query_id, ref_id, match
   >>> set(reference.values()).intersection(query.values()) == set()
   True
   >>> list(overlap(reference, query))
   [('alternate-SM25', 'SM25', 'canonical match'), ('lactic-acid-B', 'lactic-acid-A', 'review')]

Run the examples with the Python standard-library doctest runner in an
environment with RDKit and InChI support:

.. code-block:: sh

   python -m doctest -v molecule_overlap.rst

The SAMPL7 input spelling comes from the
`organizers' structure table <https://github.com/samplchallenges/SAMPL7/blob/56c855eb7b95c1aef968285c4f2e9fdc54352182/physical_property/SAMPL7_molecule_ID_and_SMILES.csv>`_.
For alternative molecular identity schemes see the
`RDKit RegistrationHash reference <https://www.rdkit.org/docs/source/rdkit.Chem.RegistrationHash.html>`_.
This project recipe was prepared with AI assistance.
