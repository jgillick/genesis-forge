"""Tidy each page before the llmstxt plugin turns it into Markdown for llms.txt.

This only changes the copies written for LLMs. The website is not affected.
"""

from bs4 import BeautifulSoup, NavigableString


def preprocess(soup: BeautifulSoup, output: str) -> None:
    # The API pages list every function's source. That's the implementation, not
    # documentation, and it more than doubles the size of the page.
    for source in soup.select("details.mkdocstrings-source"):
        source.decompose()

    # A video becomes an empty link, which says nothing
    for video in soup.select("video"):
        video.decompose()

    # A "|" in a type, like `float | None`, would be read as a new table column
    for cell in soup.select("td"):
        for text in cell.find_all(string=True):
            if "|" in text:
                text.replace_with(NavigableString(text.replace("|", "\\|")))


def on_post_build(config) -> None:
    """Leave the API reference out of llms-full.txt, which is the guide in one file.

    With the API reference it is too long for most models to read at once. Each API
    page is still linked from llms.txt, and gets its own Markdown copy.
    """
    plugin = config.plugins["llmstxt"]
    site_url = config.site_url.rstrip("/")
    path = f"{config.site_dir}/{plugin.config.full_output}"
    with open(path, encoding="utf8") as f:
        text = f.read()

    api_sections = [s for s in plugin.config.sections if s.startswith("API reference")]
    start = text.index(f"# {api_sections[0]}\n\n")
    text = text[:start] + (
        "# API reference\n\n"
        "The API reference is not included in this file. "
        f"{site_url}/llms.txt links to a Markdown copy of each page.\n"
    )
    with open(path, "w", encoding="utf8") as f:
        f.write(text)
