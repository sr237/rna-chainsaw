"""Local Streamlit interface for a trained checkpoint."""
import streamlit as st
from predict import predict_fasta
import tempfile

st.title("miRNA sequence scorer")
checkpoint=st.text_input("Checkpoint path", "outputs/best_model.pt")
upload=st.file_uploader("Upload FASTA", type=["fa","fasta","txt"])
if upload and st.button("Score sequences"):
    with tempfile.NamedTemporaryFile(suffix=".fa", delete=False) as f:
        f.write(upload.getvalue()); input_path=f.name
    output_path=input_path + ".csv"
    try:
        predict_fasta(input_path, checkpoint, output_path)
        st.dataframe(__import__("pandas").read_csv(output_path))
    except Exception as exc:
        st.error(str(exc))
