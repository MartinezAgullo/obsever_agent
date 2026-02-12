"""Entry point for running the agent"""
import asyncio
from .agent import main

if __name__ == "__main__":
    asyncio.run(main())