package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"reflect"
	"strconv"

	"github.com/dotabuff/manta"
)

// List of properties we care about
var interestingKeys = map[string]bool{
	"m_iHealth":                                    true,
	"m_iMaxHealth":                                 true,
	"m_flMana":                                     true,
	"m_flMaxMana":                                  true,
	"m_iLevel":                                     true,
	"m_iTeamNum":                                   true,
	"m_lifeState":                                  true,
	"CBodyComponent.m_cellX":                       true,
	"CBodyComponent.m_cellY":                       true,
	"CBodyComponent.m_cellZ":                       true,
	"CBodyComponent.m_angRotation":                 true,
	"m_hAssignedHero":                              true,
	"m_iPlayerID":                                  true,
	"m_iGoldBountyMax":                             true,
	"m_iGoldBountyMin":                             true,
	"m_vecPlayerTeamData.0000.m_iKills":            true,
	"m_vecPlayerTeamData.0000.m_iDeaths":           true,
	"m_vecPlayerTeamData.0000.m_iAssists":          true,
	"m_vecDataTeam.0000.m_iGoldSpentOnItems":       true,
	"m_vecDataTeam.0000.m_iGoldSpentOnConsumables": true,
	"m_vecDataTeam.0000.m_iGoldSpentOnSupport":     true,
	"m_vecDataTeam.0000.m_iGoldSpentOnBuybacks":    true,
	"m_vecDataTeam.0000.m_iGoldLostToDeath":        true,
}

// Convert any value to string for CSV
func toString(v interface{}) string {
	if v == nil {
		return ""
	}
	// Unwrap interface types properly
	val := reflect.ValueOf(v)
	switch val.Kind() {
	case reflect.Float32, reflect.Float64:
		return strconv.FormatFloat(val.Convert(reflect.TypeOf(float64(0))).Float(), 'f', -1, 64)
	case reflect.Int, reflect.Int32, reflect.Int64:
		return strconv.FormatInt(val.Int(), 10)
	case reflect.Uint, reflect.Uint32, reflect.Uint64:
		return strconv.FormatUint(val.Uint(), 10)
	case reflect.Bool:
		return strconv.FormatBool(val.Bool())
	case reflect.String:
		return val.String()
	default:
		return fmt.Sprintf("%v", v)
	}
}

func main() {
	replayFile := "C:/Users/stron/Documents/trophi-code/project-dota/replays/8398831103_2080582722.dem"
	outputFile := "frame_data.csv"

	log.Println("Opening replay:", replayFile)
	f, err := os.Open(replayFile)
	if err != nil {
		log.Fatalf("unable to open replay: %s", err)
	}
	defer f.Close()

	out, err := os.Create(outputFile)
	if err != nil {
		log.Fatalf("unable to create CSV: %s", err)
	}
	defer out.Close()

	writer := csv.NewWriter(out)
	defer writer.Flush()

	// CSV header
	header := []string{"tick", "entity_index", "class_name"}
	for k := range interestingKeys {
		header = append(header, k)
	}
	writer.Write(header)

	p, err := manta.NewStreamParser(f)
	if err != nil {
		log.Fatalf("unable to create parser: %s", err)
	}

	// Entity update handler
	p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
		// Only record once every 30 ticks (~1 second)
		if p.Tick%30 != 0 {
			return nil
		}

		data := e.Map()
		row := []string{
			strconv.Itoa(int(p.Tick)),
			strconv.Itoa(int(e.GetIndex())),
			e.GetClassName(),
		}

		for k := range interestingKeys {
			row = append(row, toString(data[k]))
		}
		writer.Write(row)
		return nil
	})

	log.Println("Starting replay parse...")
	err = p.Start()
	if err != nil {
		log.Fatalf("error while parsing replay: %s", err)
	}
	log.Println("Replay parsing completed. Output saved to", outputFile)
}
