import sqlite3

def init_db():
    conn = sqlite3.connect("agriculture.db")
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            category TEXT, -- plant or soil
            label TEXT,
            english TEXT,
            kannada TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def insert_result(image_path, category, label, en, kn):
    conn = sqlite3.connect("agriculture.db")
    cur = conn.cursor()
    cur.execute("INSERT INTO results(image_path, category, label, english, kannada) VALUES (?,?,?,?,?)",
                (image_path, category, label, en, kn))
    conn.commit()
    conn.close()
