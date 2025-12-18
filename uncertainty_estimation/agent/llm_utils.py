import aiohttp
import openai


class AsyncClient(openai.AsyncClient):
    async def tokenize(self, *args, **kwargs):
        pass
