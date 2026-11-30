from sc2 import maps
from sc2.maps import get_map
from sc2.player import Easy, Bot, Race
from sc2.constants import *
from sc2.bot_ai import BotAI
from sc2.game_loop import run_host_and_join
from sc2.maps import get_map
from sc2.player import Easy, Bot, Race
from sc2.constants import *
from sc2.bot_ai import BotAI
from sc2.game_loop import run_host_and_join

class ProtossBot(BotAI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_count = 0
        self.stargate_count = 0
        self.void_ray_count = 0
        self.nexus_count = 0
        self.gateway_count = 0
        self.cyber_core_count = 0
        self.pylon_count = 0
        self.completed_nexus_count = 0

    def on_start(self):
        self.base_count = 0
        self.stargate_count = 0
        self.void_ray_count = 0
        self.nexus_count = 0
        self.gateway_count = 0
        self.cyber_core_count = 0
        self.pylon_count = 0
        self.completed_nexus_count = 0

    def on_step(self, iteration):
        # Manage resources and worker distribution
        if self.own_minerals >= 100:
            self.select_build_worker()
        elif self.own_minerals < 50:
            self.select_build_worker()

        # Build structures based on conditions
        if self.nexus_count < 3:
            self.build_nexus()
        elif self.stargate_count < 3 and self.nexus_count >= 3:
            self.build_stargate()
        elif self.pylon_count < 5:
            self.build_pylon()
        elif self.gateway_count < 1:
            self.build_gateway()
        elif self.cyber_core_count < 1:
            self.build_cybernetics_core()
        elif self.completed_nexus_count < 3:
            self.build_gas()

        # Train units
        if self.stargate_count >= 1 and self.void_ray_count < 5:
            self.train_void_ray()
        elif self.void_ray_count >= 5:
            self.attack_with_void_rays()

        # Combat
        if self.void_ray_count > 5:
            self.attack_enemy_with_void_rays()
        elif self.nexus_count == 0:
            self.attack_with_workers()

        # Chrono boost
        if self.completed_nexus_count > 0:
            self.chrono_boost_active_nexus()

    def build_nexus(self):
        self.build(Nexus)

    def build_stargate(self):
        self.build(Stargate)

    def build_pylon(self):
        self.build(Pylon)

    def build_gateway(self):
        self.build(Gateway)

    def build_cybernetics_core(self):
        self.build(CyberneticsCore)

    def build_gas(self):
        self.build(Gas)

    def train_void_ray(self):
        self.train(VoidRay)

    def attack_with_void_rays(self):
        self.attack(self.enemy_unit_select())

    def attack_enemy_with_void_rays(self):
        self.attack(self.enemy_unit_select())

    def attack_with_workers(self):
        self.attack(self.enemy_unit_select())

    def chrono_boost_active_nexus(self):
        self.chrono_boost(self.select_unit(Nexus))

def run_bot():
    bot = ProtossBot(Race.Protoss, Easy.Protoss)
    run_host_and_join(bot, maps.get("2CatalystLE"), Easy.Protoss)

if __name__ == "__main__":
    run_bot()