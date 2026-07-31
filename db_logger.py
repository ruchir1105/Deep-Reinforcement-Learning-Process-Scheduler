import sqlite3
import os

class SQLiteLogger:
    def __init__(self, db_path="training_metrics.sqlite", table_name="training_logs"):
        self.db_path = db_path
        self.table_name = table_name
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(f'''
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                iteration INTEGER,
                run_type TEXT,
                avg_reward REAL,
                entropy REAL,
                aux_loss REAL,
                policy_loss REAL,
                value_loss REAL,
                approx_kl REAL,
                clip_fraction REAL,
                expl_variance REAL,
                gate_pass_rate REAL,
                eval_wait_time REAL,
                eval_ctx_switches REAL,
                PRIMARY KEY (iteration, run_type)
            )
        ''')
        conn.commit()
        conn.close()

    def log_iteration(self, iter_num: int, run_type: str, data_dict: dict):
        """
        Idempotent insert or replace into the database.
        run_type distinguishes 'dual_head' from 'single_head'.
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(f'''
            INSERT OR REPLACE INTO {self.table_name} (
                iteration, run_type, avg_reward, entropy, aux_loss, policy_loss, 
                value_loss, approx_kl, clip_fraction, expl_variance, 
                gate_pass_rate, eval_wait_time, eval_ctx_switches
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            int(iter_num),
            str(run_type),
            float(data_dict.get('avg_reward', 0.0)),
            float(data_dict.get('entropy', 0.0)),
            float(data_dict.get('aux_loss', 0.0)),
            float(data_dict.get('policy_loss', 0.0)),
            float(data_dict.get('value_loss', 0.0)),
            float(data_dict.get('approx_kl', 0.0)),
            float(data_dict.get('clip_fraction', 0.0)),
            float(data_dict.get('explained_variance', 0.0)),
            float(data_dict.get('gate_pass_rate', 0.0)),
            float(data_dict.get('eval_wait_time', 0.0)),
            float(data_dict.get('eval_ctx_switches', 0.0))
        ))
        conn.commit()
        conn.close()
