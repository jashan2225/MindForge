from app.retrieval import chunk_text
text = " ".join(
    f'Word{i}' for i in range(1, 401)

)

chunks = chunk_text(text, chunk_size=150, overlap=30)

print("Total words:", len(text.split()))
print("Total chucnks:", len(chunks))


for index in range(len(chunks) - 1):

    previous = chunks[index].split()
    following = chunks[index + 1].split()

    print(
        f"\nOverlap test {index + 1}:",
        previous[-30:] == following[:30]
    )
