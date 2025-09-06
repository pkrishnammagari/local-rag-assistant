import os
import arxiv
import re
from unidecode import unidecode

# --- Configuration ---
# The search query to find relevant papers.
# This is the core of our dataset's topic.
SEARCH_QUERY = "Large Language Models"

# The maximum number of papers to download.
MAX_RESULTS = 100 # Start with 100, can be increased to 1000+ later

# The directory to save the downloaded PDFs.
OUTPUT_DIR = "arxiv_papers"


# --- Helper function to create a clean, valid filename from a paper's title ---
def sanitize_filename(title):
    """
    Cleans a string to be a valid filename.
    Removes special characters, limits length, and removes non-ASCII chars.
    """
    # Remove non-ASCII characters
    cleaned_title = unidecode(title)
    # Replace spaces and special characters with an underscore
    cleaned_title = re.sub(r'[\s\W]+', '_', cleaned_title)
    # Truncate to a reasonable length to avoid OS limits
    return cleaned_title[:200]


# --- Main Data Acquisition Script ---
if __name__ == "__main__":
    # Create the output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created directory: {OUTPUT_DIR}")

    print(f"Searching for '{SEARCH_QUERY}' on arXiv...")

    # Construct the search query using the arxiv library
    # We sort by the last updated date to get the most recent papers
    search = arxiv.Search(
      query=SEARCH_QUERY,
      max_results=MAX_RESULTS,
      sort_by=arxiv.SortCriterion.LastUpdatedDate
    )

    # A set to keep track of downloaded paper titles to avoid duplicates
    downloaded_titles = set()
    papers_downloaded = 0

    # Iterate over the search results
    for result in search.results():
        try:
            # Create a clean filename from the paper's title
            filename = sanitize_filename(result.title) + ".pdf"
            filepath = os.path.join(OUTPUT_DIR, filename)

            # Avoid re-downloading if we already have this paper
            if filename in downloaded_titles:
                print(f"Skipping duplicate: {result.title}")
                continue

            # Download the PDF
            result.download_pdf(dirpath=OUTPUT_DIR, filename=filename)
            
            print(f"[{papers_downloaded + 1}/{MAX_RESULTS}] Downloaded '{result.title}'")

            downloaded_titles.add(filename)
            papers_downloaded += 1

        except Exception as e:
            # Handle potential errors during download (e.g., network issues, timeouts)
            print(f"!! ERROR downloading '{result.title}': {e}")
    
    print(f"\nFinished. Downloaded {papers_downloaded} papers to '{OUTPUT_DIR}'.")