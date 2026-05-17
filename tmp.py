import sqlite3
conn=sqlite3.connect('saves/knowledge_base_data/chroma_data/kb_c9b02238b9d70234eb778b3338f5d9f5/chromadb/chroma.sqlite3')
cur=conn.cursor()
cur.execute('SELECT count(*) FROM embeddings')
print(cur.fetchall())
