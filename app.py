import chromadb
from google import genai
from google.genai import types
import streamlit as st
import PyPDF2
import json

# --- 1. UI SETUP ---
st.markdown("<h1 style='color:#4CAF50;text-align:center;'>🤖 AI Contract Risk Screener</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size:18px;text-align:center;'>Upload the Vendor Contract below to begin analysis.</p>", unsafe_allow_html=True)
st.markdown("---")

# --- 2. AI & DATABASE INITIALIZATION ---
# Fetching the API key securely from Streamlit's secret vault
ai_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Reading the internal company policies from the local file
with open("company_policy.txt", "r", encoding="utf-8") as file:
    raw_document = file.read()

# Chunking the document by paragraphs for the vector database
document_chunks = raw_document.split("\n\n")
chunk_ids = [f"chunk_{i}" for i in range(len(document_chunks))]

# Initializing ChromaDB and creating the policy collection
db_client = chromadb.Client()
collection = db_client.get_or_create_collection("company_policies")

# Loading the policy chunks into the database (only if it's empty to prevent duplicates)
if collection.count() == 0:
    collection.add(
        documents=document_chunks,
        ids=chunk_ids
    )

# --- 3. FILE UPLOAD & PROCESSING ---
# Creating the drag-and-drop file uploader for the user
uploaded_file = st.file_uploader("Upload a Vendor Contract (PDF)", type="pdf")

if uploaded_file is not None:
    # Extracting text from the uploaded PDF
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    contract_text = ""
    for page in pdf_reader.pages:
        contract_text += page.extract_text() + "\n"

    # --- 4. CONTRACT ANALYSIS (TRIGGERED BY BUTTON) ---
    # Using a standard Streamlit button for the trigger
    if st.button("🔍 Scan Contract for Risks"): 
        
        # Querying the vector database for relevant company policies
        result = collection.query(
            query_texts=[contract_text],
            n_results=3
        )
        best_matches = result['documents'][0][:3]

        # Defining strict instructions to force a JSON output from the AI
        system_rules = """You are an elite corporate lawyer. 
                        Compare the uploaded vendor contract against the provided company policies. 
                        Find any clauses in the contract that violate our policies.
                        Return a raw json file in this exact format:
                        {
                            "risks_found": [
                                {
                                "clause_in_contract": "The exact text from the contract",
                                "violated_policy": "The name of our policy it violates",
                                "explanation": "Why this is dangerous for the company",
                                "suggested_rewrite": "How the vendor should rewrite it to comply with our rules"
                                }
                            ]
                        }"""
        
        # Augmenting the prompt with database context and user contract
        augmented_prompt = f"COMPANY POLICIES: {best_matches} \n\n VENDOR CONTRACT: {contract_text}"

        # Generating the response from Gemini
        ai_response = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=augmented_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_rules,
                response_mime_type="application/json"
            )
        )

        # Parsing the JSON response and storing it in the Streamlit session state
        parsed_data = json.loads(ai_response.text)
        st.session_state["parsed_data"] = parsed_data

    # --- 5. UI RENDERING & EXPORT ---
    # Checking if we have data to display (survives screen refreshes)
    if "parsed_data" in st.session_state:
        parsed_data = st.session_state["parsed_data"]
        
        st.subheader("📑 Contract Audit Report")

        # Building the text string for the downloadable report
        report_text = "📑 CONTRACT AUDIT REPORT\n"
        report_text += "=========================================\n\n"

        # Rendering each risk on the screen and appending it to the download string
        for risk in parsed_data["risks_found"]:
            # Displaying on UI
            st.error(f"🚨 **Violated Policy:** {risk['violated_policy']}")
            st.markdown(f"**Found in Contract:** _{risk['clause_in_contract']}_")
            st.markdown(f"**Explanation:** {risk['explanation']}")
            st.success(f"✅ **Suggested Rewrite:** {risk['suggested_rewrite']}")
            st.divider()

            # Appending to text file string
            report_text += f"🚨 VIOLATED POLICY: {risk['violated_policy']}\n"
            report_text += f"Found in Contract: {risk['clause_in_contract']}\n"
            report_text += f"Explanation: {risk['explanation']}\n"
            report_text += f"✅ Suggested Rewrite: {risk['suggested_rewrite']}\n"
            report_text += "-----------------------------------------\n\n"

        # Providing the download button for the generated report
        st.download_button(
            label="📥 Download Official Audit Report",
            data=report_text,
            file_name="contract_audit_report.txt",
            mime="text/plain"
        )