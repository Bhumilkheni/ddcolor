from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="piddnad/DDColor-models",
    filename="ddcolor_modelscope.pth",
    local_dir="models",
)
print("Saved to", path)
