from dotenv import load_dotenv
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader

load_dotenv()
import os

# DOWNLOAD_FOLDER = "downloads"
# EXTRACTED_TEXT_FOLDER = "llama_parser_extracted_text"
# if not os.path.exists(EXTRACTED_TEXT_FOLDER):
#     os.makedirs(EXTRACTED_TEXT_FOLDER)


import nest_asyncio
import pandas as pd
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader

nest_asyncio.apply()


def parse_pdfs_and_update_csv(csv_path, output_csv_path, data_dir):
    """
    Parses PDF files listed in a CSV file, extracts content using LlamaParse,
    and appends the content as a new column in the CSV.

    Args:
        csv_path (str): Path to the input CSV file.
        output_csv_path (str): Path to save the updated CSV file.
        data_dir (str): Directory containing PDF files.
    """
    # Initialize the parser
    parser = LlamaParse(
        result_type="text",  # "markdown" and "text" are available
        verbose=True,
    )

    # Configure file extractor for PDFs
    file_extractor = {".pdf": parser}

    # Read the CSV
    df = pd.read_csv(csv_path)

    # Ensure the "content" column exists
    df["content"] = None  # Create an empty column for parsed content

    # Load and parse each document in the directory
    for index, row in df.iterrows():
        print(row["PDF URL"])
        pdf_file_name = f"{row['PDF URL'].replace(":", "-").replace(".", "_")}.pdf"
        print(pdf_file_name)
    #     pdf_path = f"{data_dir}/{pdf_file_name}"

    #     try:
    #         # Load the PDF and extract content
    #         documents = SimpleDirectoryReader(
    #             pdf_path, file_extractor=file_extractor
    #         ).load_data()
    #         # Add parsed content to the row
    #         df.at[index, 'content'] = documents[0].text if documents else "No content extracted"
    #     except Exception as e:
    #         print(f"Error processing {pdf_file_name}: {e}")
    #         df.at[index, 'content'] = f"Error: {e}"

    # # Save the updated CSV
    # df.to_csv(output_csv_path, index=False)
    # print(f"Updated CSV saved at: {output_csv_path}")


# Example Usage
parse_pdfs_and_update_csv(
    csv_path="arxiv_data.csv",
    output_csv_path="arxiv_data.csv",
    data_dir="./downloads",
)


# def extract_text_from_pdfs():
#     # set up parser
#     parser = LlamaParse(
#         result_type="text"  # "markdown" and "text" are available
#     )
#     # use SimpleDirectoryReader to parse our file
#     file_extractor = {".pdf": parser}

#     for pdf_file in os.listdir(DOWNLOAD_FOLDER):
#         pdf_path = os.path.join(DOWNLOAD_FOLDER, pdf_file)
#         extracted_text_path = os.path.join(EXTRACTED_TEXT_FOLDER, pdf_file.replace(".pdf", ".txt"))
#         try:
#             documents = SimpleDirectoryReader(input_files=[pdf_path], file_extractor=file_extractor).load_data()
#             with open(extracted_text_path, "w", encoding="utf-8") as f:
#                 f.write(documents)
#             print(f"Extracted text for: {pdf_file}")
#         except Exception as e:
#             print(f"Failed to extract text for {pdf_file}: {e}")


# extract_text_from_pdfs()
