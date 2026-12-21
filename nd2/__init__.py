"""ND2 (Nội dung 2): incremental learning of the Check A classifier on KB1 phase (a), flows 1 and 12.

incremental.py   splits KB1 train into Wave 1 / Wave 2 by malicious family, trains base_wave1, then adapts it
                 to Wave 2 naively (naive_wave2) or with a stratified Wave 1 replay buffer (replay_wave2);
                 reports recall on old and new families, forgetting, held-out families and test_tau2.
compare_nd2.py   one table for base_wave1, naive_wave2, replay_wave2 and the joint ND3-2 model (upper bound).
Reuses nd3.data (SHA-256 checked splits, flow never a feature), nd3.metrics and nd3.train_mdeberta.
"""
