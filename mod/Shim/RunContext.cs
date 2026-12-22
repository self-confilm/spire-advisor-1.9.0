using System;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireHost.Driver;

// The members of the host's RunContext / EpisodeCounters that the encoder (HostSrc, unmodified) reads, implemented for
// the real client across both singleplayer (1 seat) and multiplayer co-op (2-4 seats).

/// <summary>Public win history (obs O3, GLOBAL 44-48): the host counts CombatManager.CombatWon; see SpireAdvisor.Game.WinHistory.</summary>
public sealed class EpisodeCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;
}

public static class SeatStatusBit
{
    public const int Proceeded = 1 << 0;
    public const int VotedMap = 1 << 1;
    public const int ActReady = 1 << 2;
    public const int VotedSharedEvent = 1 << 3;
    public const int VotedTreasure = 1 << 4;
    public const int RestDone = 1 << 5;
}

public static class LocalSeatResolver
{
    public static bool TryResolve(RunState? run, out Player? me, out int mySeat)
    {
        me = null;
        mySeat = -1;
        if (run == null || run.Players.Count == 0)
        {
            return false;
        }
        if (run.Players.Count == 1)
        {
            me = run.Players[0];
            mySeat = 0;
            return me != null;
        }
        try
        {
            if (LocalContext.NetId.HasValue)
            {
                me = LocalContext.GetMe(run);
            }
            else if (RunManager.Instance?.NetService != null)
            {
                me = run.GetPlayer(RunManager.Instance.NetService.NetId);
            }
        }
        catch
        {
            me = null;
        }
        if (me == null)
        {
            return false;
        }
        mySeat = run.GetPlayerSlotIndex(me);
        return mySeat >= 0 && mySeat < run.Players.Count;
    }
}

public sealed class RunContext
{
    public RunContext(RunState run, EpisodeCounters counters)
    {
        Run = run;
        Counters = counters;
    }

    public RunState Run { get; }

    public RunManager RunManager => RunManager.Instance;

    public EpisodeCounters Counters { get; }

    /// <summary>Public draw-pile position knowledge maintained by read-only Harmony hooks (DrawKnowledgeTracker).</summary>
    public DrawPileKnowledge DrawKnowledge { get; } = new DrawPileKnowledge();

    public bool IntentPerformed(Creature enemy) => SpireAdvisor.Game.IntentTracker.IntentPerformed(enemy);

    /// <summary>The local potion popup's view.</summary>
    public bool IsPotionQueued(PotionModel potion) => potion.IsQueued;

    public DecisionKind SeatScreen(int seat)
    {
        if (seat < 0 || seat >= Run.Players.Count)
        {
            return DecisionKind.None;
        }
        try
        {
            Player p = Run.Players[seat];
            RunManager? rm = RunManager.Instance;
            NetScreenType screen = rm?.InputSynchronizer != null
                ? rm.InputSynchronizer.GetScreenType(p.NetId)
                : NetScreenType.None;
            switch (screen)
            {
                case NetScreenType.Map:
                    return DecisionKind.Map;
                case NetScreenType.Rewards:
                    return DecisionKind.Reward;
                case NetScreenType.CardSelection:
                    return DecisionKind.CardSelect;
                case NetScreenType.SharedRelicPicking:
                    return DecisionKind.Treasure;
                case NetScreenType.GameOver:
                    return DecisionKind.Terminal;
            }
            AbstractRoom? room = Run.CurrentRoom;
            return room switch
            {
                CombatRoom => CombatManager.Instance.IsInProgress ? DecisionKind.Combat : DecisionKind.None,
                EventRoom => DecisionKind.Event,
                MerchantRoom => DecisionKind.Shop,
                RestSiteRoom => DecisionKind.Rest,
                TreasureRoom => DecisionKind.Treasure,
                MapRoom => DecisionKind.Map,
                _ => DecisionKind.None,
            };
        }
        catch
        {
            return DecisionKind.None;
        }
    }

    public int SeatStatusBits(int seat)
    {
        if (seat < 0 || seat >= Run.Players.Count)
        {
            return 0;
        }
        int bits = 0;
        try
        {
            Player p = Run.Players[seat];
            RunManager? rm = RunManager.Instance;
            if (rm == null)
            {
                return 0;
            }
            bool votedMap = rm.MapSelectionSynchronizer?.GetVote(p).HasValue == true;
            if (votedMap)
            {
                bits |= SeatStatusBit.VotedMap;
            }
            NetScreenType screen = rm.InputSynchronizer != null
                ? rm.InputSynchronizer.GetScreenType(p.NetId)
                : NetScreenType.None;
            if (votedMap || (screen == NetScreenType.Map && Run.CurrentRoom is not MapRoom))
            {
                bits |= SeatStatusBit.Proceeded;
            }
            var readyPlayers = rm.ActChangeSynchronizer?._readyPlayers;
            if (readyPlayers != null && seat < readyPlayers.Count && readyPlayers[seat])
            {
                bits |= SeatStatusBit.ActReady;
            }
            if (Run.CurrentRoom is EventRoom
                && rm.EventSynchronizer?._canonicalEvent is { IsShared: true }
                && rm.EventSynchronizer.GetPlayerVote(p).HasValue)
            {
                bits |= SeatStatusBit.VotedSharedEvent;
            }
            if (Run.CurrentRoom is TreasureRoom
                && rm.TreasureRoomRelicSynchronizer?.CurrentRelics != null
                && rm.TreasureRoomRelicSynchronizer.GetPlayerVote(p)?.voteReceived == true)
            {
                bits |= SeatStatusBit.VotedTreasure;
            }
            var restSites = rm.RestSiteSynchronizer?._restSites;
            if (Run.CurrentRoom is RestSiteRoom
                && restSites != null
                && seat < restSites.Count
                && restSites[seat].completionTaskSource.Task.IsCompleted)
            {
                bits |= SeatStatusBit.RestDone;
            }
        }
        catch
        {
            // Never disrupt frame encoding if a synchronizer is mid-transition.
        }
        return bits;
    }
}
