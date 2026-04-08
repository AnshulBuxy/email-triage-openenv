from email_triage_env.openenv_compat import create_fastapi_app
from email_triage_env.server.environment import EmailTriageEnvironment


env = EmailTriageEnvironment(default_task_id="easy", seed=7)
app = create_fastapi_app(env)
