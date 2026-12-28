"""CADELYT unified RLVR toolkit.

Three zero-dependency, SQLite-backed environments share the same deterministic
reset/step/evaluate contract:

* ``supportdesk`` - customer-support refunds and policy compliance
* ``fintechledger`` - banking wire disputes, AML locks, and reversals
* ``opsinventory`` - warehouse allocation, hazmat/cold-chain, and safety stock
"""

__version__ = "0.3.0"
__all__ = ["__version__"]
