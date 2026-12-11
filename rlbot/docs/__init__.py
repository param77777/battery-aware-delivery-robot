"""Phase-2 package docs.

``python -m rlbot.docs.mdp`` regenerates ``docs/MDP.md`` from the config.
The module is imported explicitly (``from rlbot.docs.mdp import ...``); this
package deliberately does not import it so that ``python -m rlbot.docs.mdp``
does not run the module twice.
"""
