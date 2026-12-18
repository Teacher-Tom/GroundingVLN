// Times are in seconds, measured from changes to the recorded current subtask.
// Both videos in each comparison share the same R2R-CE val_unseen dataset index.
const kitchenReplay = {
  id:39, title:"Kitchen to bedroom", times:[null,20.533],
  steps:[[0,"Walk into the kitchen area. Walk by the sink and oven."],[10.267,"Walk straight into the hallway, turn right into the little room."],[15.4,"Turn left and walk into the bedroom. Stop by the corner of the bed."]]
};
const kitchenComparison = {
  id:55, title:"Through the kitchen", times:[20,16.067], sft:false,
  steps:[[0,"Walk through the kitchen and walk out the door into the hallway. Turn right and then left and enter the door closest to the table. Enter the room and wait there."]],
  insight:"Four seconds in, GroundingVLN is walking between the kitchen counters. The SFT agent has turned toward the sofa and takes a different hallway."
};
const sharedScenes = [
  { id:96, title:"Hallway to wooden table", times:[13.067,13.533], sft:false,
    steps:[[0,"Walk towards the hallway to the left of the refrigerator."],[10,"Keep walking straight and wait by the wooden table with some white appliances to the right."]],
    insight:"The routes diverge near the refrigerator. GroundingVLN follows the hallway to the wooden table, while the SFT agent stays near the kitchen counter." },
  { id:7, title:"Across the bar", times:[11.867,9.933], sft:true,
    steps:[[0,"Walk across the room and wait at the far end of the bar."]],
    insight:"Both agents find the end of the bar. Follow the yellow lines to compare how they approach the same landmark." },
  { id:22, title:"Bedroom to bedroom", times:[27.867,12.333], sft:true,
    steps:[[0,"Leave the bathroom and bedroom and go into the hall."],[8.267,"Walk straight down the hall and enter the bedroom across from the starting room."],[11.267,"Stop in the doorway to this bedroom."]],
    insight:"Both agents finish within the success radius. The instruction specifies the doorway, so the final stopping decision matters as much as finding the bedroom." },
  { id:42, title:"Kitchen to dining area", times:[20.6,17.267], sft:true,
    steps:[[0,"Go into the kitchen area. Turn left."],[9.467,"Take the first right into the dining area."],[11.6,"Walk past the dining table. Stop left of the tall lamp with a white lampshade."]],
    insight:"Both agents navigate the turns and reach the dining area. The lamp provides the final cue for where to stop." }
];
const replayScenes = [kitchenReplay, ...sharedScenes];
const comparisonScenes = [kitchenComparison, ...sharedScenes];
// Table 1 in sections/tables/main_results.tex. Each row lists the method, reference,
// samples, backbone, R2R-CE [NE, OS, SR, SPL] and RxR-CE [NE, SR, SPL, nDTW].
const mainResults = [
  ["HPN+DN","Krantz et al. (2021)",null,null,[6.31,40,36,34],[]],
  ["CMA","Hong et al. (2022)",null,null,[6.2,52,41,36],[8.76,26.5,22.1,47]],
  ["GridMM","Wang et al. (2023a)",null,null,[5.11,61,49,41],[]],
  ["ETPNav","An et al. (2025)",null,null,[4.71,65,57,49],[5.64,54.7,44.8,61.9]],
  ["ScaleVLN","Wang et al. (2023b)","4.9M",null,[4.8,null,55,51],[]],
  ["InstructNav","Long et al. (2025)","0",null,[6.89,null,31,24],[]],
  ["SmartWay","Shi et al. (2025)","0",null,[7.01,51,29,22.5],[]],
  ["OpenNav","Qiao et al. (2025)","0",null,[6.7,23,19,16.1],[]],
  ["HSGM","Li et al. (2026)","0",null,[5.42,58.7,47.9,32.8],[7.43,41.8,25.1,54.9]],
  ["VLN-R1","Qi et al. (2025)","1.83M","7B",[7,41.2,30.2,21.8],[9.1,22.7,17.6,null]],
  ["NaVid","Zhang et al. (2024)","1.28M","7B",[5.47,49.1,37.4,35.9],[]],
  ["NaVILA","Cheng et al. (2025)","13.1M","8B",[5.22,62.5,54,49],[6.77,49.3,44,58.8]],
  ["Uni-NaVid","Zhang et al. (2025a)","3.58M","7B",[5.58,53.5,47,42.7],[6.24,48.7,40.9,null]],
  ["StreamVLN","Wei et al. (2025)","~26.3M","7B",[4.98,64.2,56.9,51.9],[6.22,52.9,46,61.9]],
  ["NavFoM","Zhang et al. (2026a)","12.7M","7B",[4.61,72.1,61.7,55.3],[4.74,64.4,56.2,65.8]],
  ["MapDream","Lian et al. (2026)","1.7M","2B+",[4.59,64.4,59.8,54.4],[4.96,59.4,49.2,null]],
  ["DualVLN (S2)+SPF","Wei et al. (2026)","~12.0M","7B",[4.25,68.3,60.9,55.2],[5.71,63.5,55,46.8]],
  ["DualVLN","Wei et al. (2026)","~12.0M","7B+",[4.05,70.7,64.3,58.5],[4.58,61.4,51.8,70]],
  ["JanusVLN","Zeng et al. (2026)","10.69M","7B",[4.78,65.2,60.5,56.8],[6.06,56.2,47.5,62.1]],
  ["AwareVLN","Guo et al. (2026)","15.0M","8B",[4.02,73.5,65.4,55.1],[3.95,67.6,56.1,65.7]],
  ["ABot-N0","Chu et al. (2026)","21.9M","4B+",[3.78,70.8,66.4,63.9],[3.83,69.3,60,null]],
  ["GroundingVLN","Ours","188K","4B",[3.66,74.8,69.9,64.1],[3.54,75.1,62,75.3]]
];

// Transfer uses only R2R during training.
const resultTables = [
  ["R2R to RxR transfer · val_unseen",["Method","NE","OS","SR","SPL"],[
    ["NaVid",8.41,34.5,23.8,21.2],["MonoDream",8.57,35.9,25.1,21.6],
    ["Progress-Think",8.3,38.3,27.5,22.7],["NaVILA",8.78,46.8,34.3,28.2],
    ["AwareVLN",7.15,51,39.8,36],["GroundingVLN",5.21,65.8,59.9,48.2]
  ]],
  ["Ablation · R2R-CE val_unseen",["Method","NE","OS","SR","SPL"],[
    ["Without object tags",3.94,68.8,66.1,62.8],["Without temporal alignment",4.48,67.8,62.2,58.1],
    ["Without GEAR",4.65,66,57.2,49.5],["Without subtask decomposition",4.05,74.9,68.1,62.2],
    ["2D pixel-distance reward",4.07,73.2,66.2,60.7],["GroundingVLN",3.66,74.8,69.9,64.1]
  ]]
];
const gains = [["R2R-CE","ABot-N0",66.4,69.9],["RxR-CE","ABot-N0",69.3,75.1],["R2R to RxR","AwareVLN",39.8,59.9],["GEAR ablation","Without GEAR",57.2,69.9]];
