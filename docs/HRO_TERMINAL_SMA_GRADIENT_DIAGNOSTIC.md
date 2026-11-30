# Terminal Parameter 2-SMA gradient diagnostic

The selected protected HTF candidate was audited on the six fitting cases with a fixed query grid that includes normalized times 0.00, 0.51, 0.76, 0.90, and 1.00. The audit performs autograd only and records no parameter updates, validation scoring, sealed-test access, or solver calls.

The terminal Parameter 2-SMA auxiliary gradient is opposed to the entry-field gradient for all three seeds. The cosine values are **−0.220, −0.293, and −0.319**, with mean **−0.277**. It is also opposed to the terminal HTF auxiliary gradient for all three seeds, with mean cosine **−0.245**. A direct addition of a terminal SMA objective would therefore risk undoing the entry preservation and HTF gain.

Alignment with the base joint objective is seed-dependent, with values **−0.044, 0.511, and 0.916**. The terminal-SMA gradient is aligned with the Parameter 2 field-only objective, with mean cosine **0.555**, so its useful direction is material-specific and conflicts mainly with the protected entry and HTF objectives. The next training proposal should use an active-set projection against both protected objectives and retain the current strict state and field gates.
