from ddgs import DDGS

BLOCKED = ["genius.com"] # our reference answers live here so the agent search engine must not be able to access this page 

def search(query, max_results = 5):
    results = DDGS().text(f"{query} -site:genius.com", max_results = max_results)
    return[r for r in results if not any(b in r["href"] for b in BLOCKED)]


results = search("Kendrick Lamar Not Like Us whoadie meaning")
for r in results:
    print("⁄n" + r["title"])
    print(r["href"])
    print(r["body"][:200])