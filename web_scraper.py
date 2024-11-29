import requests
from bs4 import BeautifulSoup
import csv
import os
import pandas as pd

# from llama_parse import LlamaParse
# from llama_index.core import SimpleDirectoryReader
import fitz  # PyMuPDF
from dotenv import load_dotenv

load_dotenv()


# LLAMA_CLOUD_API_KEY = os.getenv('LLAMA_CLOUD_API_KEY')

# Define the URL to scrape
ARXIV_URL = "https://arxiv.org/list/cs.CV/recent"

# Folders to store arxiv downloaded files and llama parser extracted files
DOWNLOAD_FOLDER = "arxiv_downloaded_files"
FITZ_PARSED_FOLDER = "fitz_parser_extracted_text"

# Output CSV file path
OUTPUT_CSV_PATH = "arxiv_data.csv"


def scrape_arxiv(url):
    """
    Scrape metadata and PDF links from the arXiv page.
    """
    response = requests.get(url)
    soup = BeautifulSoup(response.text, "html.parser")

    data = []
    items = soup.find_all("dt")
    descriptions = soup.find_all("dd")

    for item, desc in zip(items, descriptions):
        # Extract arXiv ID
        arxiv_id_tag = item.find("a", title="Abstract")
        if not arxiv_id_tag:
            continue
        arxiv_id = arxiv_id_tag.text.strip()

        # Extract download link for PDF
        pdf_link = item.find("a", title="Download PDF")
        pdf_url = "https://arxiv.org" + pdf_link["href"] if pdf_link else None

        # Extract metadata
        metadata = desc.find("div", class_="meta")

        title_tag = metadata.find("div", class_="list-title")
        title = title_tag.text.replace("Title:", "").strip() if title_tag else "N/A"

        authors_tag = metadata.find("div", class_="list-authors")
        authors = (
            ", ".join([a.text.strip() for a in authors_tag.find_all("a")])
            if authors_tag
            else "N/A"
        )

        subjects_tag = metadata.find("div", class_="list-subjects")
        subjects = (
            subjects_tag.text.replace("Subjects:", "").strip()
            if subjects_tag
            else "N/A"
        )

        # Extract publication date if available
        publication_date = metadata.find("span", class_="list-date")
        publication_date = publication_date.text.strip() if publication_date else "N/A"

        # Append metadata
        data.append(
            {
                "arXiv ID": arxiv_id,
                "Title": title,
                "Authors": authors,
                "Subjects": subjects,
                "Publication Date": publication_date,
                "PDF URL": pdf_url,
            }
        )

    return data


def download_pdfs(data):
    """
    Download PDFs based on the scraped metadata.
    """
    for entry in data:
        arxiv_id = entry["arXiv ID"]
        pdf_url = entry["PDF URL"]
        if pdf_url:
            response = requests.get(pdf_url)
            if response.status_code == 200:
                filepath = os.path.join(
                    DOWNLOAD_FOLDER,
                    f"{arxiv_id.replace(":", "-").replace(".", "_")}.pdf",
                )
                with open(filepath, "wb") as f:
                    f.write(response.content)
                print(f"Downloaded: {filepath}")
            else:
                print(f"Failed to download PDF for {arxiv_id}")
        else:
            print(f"No PDF URL available for {arxiv_id}")


# def extract_text_from_pdfs():
#     """
#     Extract document content using LLAMA parser
#     """
#     parser = LlamaParse(
#         api_key=LLAMA_CLOUD_API_KEY,
#         result_type="text",  # "markdown" and "text" are available
#         verbose=True,
#     )

#     file_extractor = {".pdf": parser}
#     documents = SimpleDirectoryReader(
#         input_dir=DOWNLOAD_FOLDER, file_extractor=file_extractor
#     ).load_data()

#     return documents


def extract_text_from_pdfs(pdf_folder, output_folder):
    """
    Extract document content using LLAMA parser
    """

    # Iterate through all files in the folder
    for file_name in os.listdir(pdf_folder):
        # Process only PDF files
        if file_name.lower().endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, file_name)
            txt_path = os.path.join(
                output_folder, f"{os.path.splitext(file_name)[0]}.txt"
            )

            try:
                # Open the PDF file
                with fitz.open(pdf_path) as pdf_document:
                    # Extract text from each page
                    pdf_text = ""
                    for page_number in range(len(pdf_document)):
                        pdf_text += pdf_document[page_number].get_text()

                    # Save the extracted text to a .txt file
                    with open(txt_path, "w", encoding="utf-8") as txt_file:
                        txt_file.write(pdf_text)

                print(f"Extracted text from {file_name} and saved to {txt_path}")
            except Exception as e:
                print(f"Error processing {file_name}: {e}")


# def save_metadata_to_csv(scraped_data, documents, output_csv_path):
#     """
#     Save metadata to a CSV file.
#     """
#     # Combine data and documents
#     csv_rows = []
#     for item, content in zip(scraped_data, documents):
#         row = {
#             "arXiv ID": item["arXiv ID"],
#             "Title": item["Title"],
#             "Authors": item["Authors"],
#             "Subjects": item["Subjects"],
#             "Publication Date": item["Publication Date"],
#             "Content": content
#         }
#         csv_rows.append(row)

#     # Write to CSV
#     with open(output_csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
#         writer = csv.DictWriter(csv_file, fieldnames=["arXiv ID", "Title", "Authors", "Subjects", "Publication Date", "Content"])
#         writer.writeheader()
#         writer.writerows(csv_rows)

#     print(f"CSV file created successfully at: {output_csv_path}")


def save_metadata_to_csv(scraped_data, txt_folder, output_csv_path):
    """
    Save metadata to a CSV file by reading content from txt files.
    """
    csv_rows = []

    for item in scraped_data:
        # Construct the txt file path using the arXiv ID
        txt_file_path = os.path.join(
            txt_folder, f"{item['arXiv ID'].replace(":", "-").replace(".", "_")}.txt"
        )

        try:
            # Read content from the corresponding txt file
            if os.path.exists(txt_file_path):
                with open(txt_file_path, "r", encoding="utf-8") as file:
                    content = file.read()
            else:
                content = "Content not found"
        except Exception as e:
            print(f"Error reading file {txt_file_path}: {e}")
            content = "Error reading content"

        # Create a row for the CSV
        row = {
            "arXiv ID": item["arXiv ID"],
            "Title": item["Title"],
            "Authors": item["Authors"],
            "Subjects": item["Subjects"],
            "Publication Date": item["Publication Date"],
            "Content": content,
        }
        csv_rows.append(row)

    # Write rows to a CSV file
    try:
        with open(output_csv_path, mode="w", encoding="utf-8", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"Metadata successfully saved to {output_csv_path}")
    except Exception as e:
        print(f"Error writing to CSV file {output_csv_path}: {e}")


# Main script execution
if __name__ == "__main__":
    print("Scraping arXiv...")
    scraped_data = scrape_arxiv(ARXIV_URL)
    print(f"Scraped {len(scraped_data)} records.")

    print("Downloading PDFs...")
    download_pdfs(scraped_data)

    print("Extracting text from PDFs...")
    documents = extract_text_from_pdfs(DOWNLOAD_FOLDER, FITZ_PARSED_FOLDER)

    print("Saving metadata to CSV...")
    save_metadata_to_csv(scraped_data, FITZ_PARSED_FOLDER, OUTPUT_CSV_PATH)
