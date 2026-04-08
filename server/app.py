from email_triage_env.server.app import app

def main():
    import uvicorn
    import os
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 7860))
    uvicorn.run("email_triage_env.server.app:app", host=host, port=port)

if __name__ == "__main__":
    main()
